"""Bayesian scaled Dirichlet partial membership model, arXiv:2612.41277v1."""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.linalg import helmert
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import digamma, gammaln, logsumexp, softmax


@dataclass(frozen=True)
class Config:
    chains: int = 2
    iterations: int = 3600
    warmup: int = 1800
    thin: int = 4
    shared_per_chain: int = 20
    conditional: int = 8
    burn: int = 60
    stride: int = 3

    @classmethod
    def paper(cls):
        return cls(4, 20000, 10000, 50, 75, 8, 120, 5)

    def check(self):
        if min(asdict(self).values()) < 1 or self.warmup >= self.iterations:
            raise ValueError("Invalid sampling schedule")
        if (self.iterations-self.warmup)//self.thin < max(4, self.shared_per_chain):
            raise ValueError("Too few retained samples per chain")


def project(x):
    """J months -> J-1 orthonormal contrasts (rows of a Helmert matrix)."""
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] < 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite fund x month returns, at least 3 months")
    return (x-x.mean(axis=1, keepdims=True)) @ helmert(x.shape[1]).T


def member_target(x, y, beta, a, r, q=None):
    """Log density per row and gradient on sum-zero softmax logits.

    u=softmax(x-r), tau=softmax(x). Jacobian of u contributes prod(u)
    up to a constant. q=None integrates precision out using Eq. (5).
    """
    t = softmax(x, axis=1)
    v = x-r
    v = v-v.max(axis=1, keepdims=True)
    u = np.exp(v)
    norm = u.sum(axis=1, keepdims=True)
    lp = (v-np.log(norm)) @ a
    grad = a-a.sum()*u/norm
    err = y-t@beta
    ss = (err*err).sum(axis=1)
    if q is None:
        power = 2+y.shape[1]/2
        lp -= power*np.log(2+ss/2)
        q = power/(2+ss/2)
    else:
        lp -= q*ss/2
    g = (err@beta.T)*q[:, None]
    return lp, grad+t*(g-(t*g).sum(axis=1, keepdims=True))


def hyper_target(h, x):
    """Joint density in log(a), log(rho[:-1]), including log(a) Jacobian."""
    k = x.shape[1]
    a = np.exp(h[0, :k])
    r = np.r_[h[0, k:], 0.]
    v = x-r
    logu = v-logsumexp(v, axis=1, keepdims=True)
    s = logu.sum(axis=0)
    n = len(x)
    lp = n*(gammaln(a.sum())-gammaln(a).sum())+s@a
    lp += (2*h[0, :k]-a).sum() - .5*(r@r)/.75**2
    da = a*(n*(digamma(a.sum())-digamma(a))+s-1)+2
    dr = a.sum()*np.exp(logu).sum(axis=0)-n*a-r/.75**2
    return np.array([lp]), np.r_[da, dr[:-1]][None, :]


def transition(x, target, args, step, rng, centered=True):
    """Independent Hamiltonian Metropolis proposals, one decision per row."""
    p = rng.normal(size=x.shape)
    if centered:
        p -= p.mean(axis=1, keepdims=True)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        lp, g = target(x, *args)
        initial = lp-.5*(p*p).sum(axis=1)
        z = x.copy()
        for _ in range(rng.integers(3, 8)):
            p += .5*step*g
            z += step*p
            if centered:
                z -= z.mean(axis=1, keepdims=True)
            lp, g = target(z, *args)
            p += .5*step*g
        diff = lp-.5*(p*p).sum(axis=1)-initial
    prob = np.exp(np.minimum(0, np.where(np.isfinite(diff), diff, -np.inf)))
    take = rng.random(len(x)) < prob
    return np.where(take[:, None], z, x), prob


def adapt(step, prob, i):
    # Freeze after warmup. The step size is specific to a fund.
    return np.clip(step*np.exp((prob[:, None]-.8)*1.6/(i+5)**.55), 1e-6, 1.2)


def gibbs_beta(y, t, q, rng):
    # Independent N(0, 5^2) coefficients, joint update across profiles.
    w = t.T*q
    L = np.linalg.cholesky(w@t+np.eye(t.shape[1])/25)
    m = np.linalg.solve(L, w@y)
    return np.linalg.solve(L.T, m+rng.normal(size=m.shape))


def chain(y, k, cfg, rng, init=None):
    n, d = y.shape
    x = rng.normal(size=(n, k))
    x -= x.mean(axis=1, keepdims=True)
    h = np.r_[rng.normal(-.2, .2, k), np.zeros(k-1)][None, :]
    q = np.ones(n)
    if init is not None:
        t0, a0, r0, q0 = init
        x = np.log(np.maximum(t0,1e-100))+rng.normal(0,.35,(n,k))
        x -= x.mean(axis=1,keepdims=True)
        h = np.r_[np.log(a0),r0[:-1]][None,:]+rng.normal(0,.08,(1,2*k-1))
        q = q0*np.exp(rng.normal(0,.08,n))
    eps = np.full((n, 1), .06)
    heps = np.array([[.5/np.sqrt(n)]])
    draws = []
    acc = np.zeros(2)
    for i in range(cfg.iterations):
        beta = gibbs_beta(y, softmax(x, axis=1), q, rng)
        a, r = np.exp(h[0, :k]), np.r_[h[0, k:], 0.]
        x, p = transition(x, member_target, (y, beta, a, r, q), eps, rng)
        h, ph = transition(h, hyper_target, (x,), heps, rng, False)
        t = softmax(x, axis=1)
        ss = ((y-t@beta)**2).sum(axis=1)
        q = rng.gamma(2+d/2, 1/(2+ss/2))
        if i < cfg.warmup:
            eps, heps = adapt(eps, p, i), adapt(heps, ph, i)
            continue
        acc += [p.mean(), ph[0]]
        if (i+1-cfg.warmup) % cfg.thin == 0:
            ll = .5*(d*np.log(q/(2*np.pi))-q*ss).sum()
            draws.append((beta, t, np.exp(h[0, :k]), np.r_[h[0, k:], 0.], q, ll))
    return draws, acc/(cfg.iterations-cfg.warmup)


def fit(returns, k, cfg=Config(), seed=42, init=None):
    cfg.check()
    y = project(returns)
    if not 2 <= k <= len(y):
        raise ValueError("K must be between 2 and the number of development funds")
    import concurrent.futures
    with concurrent.futures.ProcessPoolExecutor(max_workers=cfg.chains) as pool:
        jobs=[pool.submit(chain,y,k,cfg,np.random.default_rng(s),init)
              for s in np.random.SeedSequence(seed).spawn(cfg.chains)]
        runs = [job.result() for job in jobs]
    draws = [item for samples, _ in runs for item in samples]
    ref = max(draws, key=lambda item: item[-1])[0]
    aligned = []
    for b, t, a, r, q, ll in draws:
        perm = linear_sum_assignment(cdist(ref, b, 'sqeuclidean'))[1]
        aligned.append((b[perm], t[:, perm], a[perm], r[perm]-r[perm[-1]], q, ll))
    result = dict(zip(('beta','tau','a','logrho','q','ll'), map(np.stack, zip(*aligned))))
    result['acceptance'] = np.stack([ac for _, ac in runs])
    return result


def infer(returns, post, cfg=Config(), seed=43):
    """Held-out Eq. (5). Each shared draw conditions all funds together."""
    cfg.check()
    y = project(returns)
    if y.shape[1] != post['beta'].shape[-1]:
        raise ValueError("Use the same return window for fit and inference")
    rng = np.random.default_rng(seed)
    nchain = len(post['acceptance'])
    ix = np.arange(len(post['beta'])).reshape(nchain, -1)
    if cfg.shared_per_chain > ix.shape[1]:
        raise ValueError("Insufficient shared draws")
    ids = ix[:, np.linspace(0, ix.shape[1]-1, cfg.shared_per_chain).round().astype(int)].ravel()
    samples, acc = [], []
    for i in ids:
        b, a, r = post['beta'][i], post['a'][i], post['logrho'][i]
        x = np.log(a)+r+rng.normal(0, .25, (len(y), len(a)))
        x -= x.mean(axis=1, keepdims=True)
        step = np.full((len(y), 1), .12)
        for j in range(cfg.burn+cfg.stride*cfg.conditional):
            x, p = transition(x, member_target, (y, b, a, r), step, rng)
            if j < cfg.burn:
                step = adapt(step, p, j)
            else:
                acc.append(p.mean())
                if (j+1-cfg.burn) % cfg.stride == 0:
                    samples.append(softmax(x, axis=1))
    return np.stack(samples), float(np.mean(acc))


def overlap(t):
    return np.clip(1-.5*cdist(t, t, 'cityblock'), 0, 1)


def similarity(draws):
    # Expectation of the overlap, not the overlap of posterior means.
    return sum(map(overlap, draws))/len(draws)


def marginal_waic(returns, post, particles=4096, seed=44):
    """Monte Carlo integration over the membership prior conditional on q.
    Reports the lower 10% quantile of effective particle counts as a warning.
    """
    rng = np.random.default_rng(seed)
    y = project(returns)
    ss = (y*y).sum(axis=1)
    lls, ess = [], []
    for a, r, b, q in zip(post['a'], post['logrho'], post['beta'], post['q']):
        t = rng.dirichlet(a, size=particles)*np.exp(r-r.max())
        mu = (t/t.sum(axis=1, keepdims=True))@b
        dist = (mu*mu).sum(axis=1)[:, None]+ss-2*mu@y.T
        lw = -.5*dist*q
        s = logsumexp(lw, axis=0)
        lls.append(.5*y.shape[1]*np.log(q/(2*np.pi))+s-np.log(particles))
        ess.extend(np.exp(2*s-logsumexp(2*lw, axis=0)))
    lppd = logsumexp(lls, axis=0)-np.log(len(lls))
    return float(-2*(lppd-np.var(lls, axis=0, ddof=1)).sum()), float(np.quantile(ess,.1))


def split_rhat(post):
    """Basic split R-hat for log likelihood and label-invariant fitted values."""
    chains = len(post['acceptance'])
    z = np.column_stack([post['ll'], (post['tau']@post['beta']).reshape(len(post['ll']), -1)])
    z = z.reshape(chains, -1, z.shape[-1])
    m = z.shape[1]//2
    z = np.concatenate([z[:, :m], z[:, -m:]])
    w = z.var(axis=1, ddof=1).mean(axis=0)
    r = np.sqrt(1-1/m+z.mean(axis=1).var(axis=0, ddof=1)/np.maximum(w, 1e-30))
    return dict(log_likelihood=float(r[0]), fitted_p95=float(np.quantile(r[1:], .95)),
                fitted_max=float(r[1:].max()))
