"""Baselines, holdings validation, peer ranking and historical calibration."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from model import overlap

FIVE = ['sharpe','fit_distance','corr','return_distance','resid_corr']


def sharpe(z, f):
    """Inputs are centered, funds and ETFs in rows."""
    m = len(f)
    w0 = np.full(m, 1/m)
    basis = f[:-1]-f[-1]
    coef = np.linalg.lstsq(basis.T, (z-f[-1]).T, rcond=None)[0].T
    signed = np.column_stack((coef, 1-coef.sum(axis=1)))
    weights = []
    for y in z:
        def objective(w):
            e = w@f-y
            return (.5*e@e)/len(e), (f@e)/len(e)
        fit = minimize(objective, w0, jac=True, method='SLSQP',
                       constraints={'type':'eq', 'fun':lambda w: w.sum()-1,
                                    'jac':lambda w: np.ones(m)},
                       bounds=[(0, 1)]*m, options={'ftol':1e-10,'maxiter':1000})
        if not fit.success:
            raise ValueError("Sharpe fit failed: "+fit.message)
        weights.append(np.where(fit.x < 1e-10, 0, fit.x))
    return np.stack(weights), signed


def scores(x, pm, etfs=None):
    z = x-x.mean(axis=1, keepdims=True)
    out = dict(pm=pm, corr=np.corrcoef(z), random=np.zeros_like(pm))
    if etfs is not None:
        f = etfs-etfs.mean(axis=1, keepdims=True)
        w, signed = sharpe(z, f)
        fitted = w@f
        e = z-fitted
        norms = np.linalg.norm(e, axis=1)
        if (norms < 1e-9).any():
            raise ValueError("Zero Sharpe residual: correlation is undefined")
        out.update(sharpe=overlap(w), signed=-.5*cdist(signed, signed, 'cityblock'),
                   fit_distance=-cdist(fitted, fitted)/np.sqrt(z.shape[1]),
                   return_distance=-cdist(z, z)/np.sqrt(z.shape[1]),
                   resid_corr=np.corrcoef(e))
    return out


def pairs(names, family, matrices):
    i, j = np.triu_indices(len(names), 1)
    keep = family[i] != family[j]
    i, j = i[keep], j[keep]
    if not len(i):
        raise ValueError('No cross-family pairs in this sample')
    return pd.DataFrame({'left':names[i], 'right':names[j],
                         **{key:val[i,j] for key,val in matrices.items()}})


def directions(table):
    rev = table.rename(columns={'left':'right','right':'left'})
    return pd.concat([table,rev], ignore_index=True)


def holdings(path, names, last_month):
    """One later snapshot per fund per quarter. Blank keys count toward coverage."""
    h = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {'date','fund','value','stock','size','industry'} <= set(h):
        raise ValueError('Holdings need date,fund,value,stock,size,industry')
    h = h[h.fund.isin(names)].copy()
    h['date'] = pd.to_datetime(h.date, format='%Y-%m-%d')
    h['value'] = pd.to_numeric(h.value)
    if h.empty or h.date.isna().any() or (h.date.dt.to_period('M') <= last_month).any():
        raise ValueError('Expected holdings after return window for sample funds')
    if not np.isfinite(h.value).all() or (h.value <= 0).any():
        raise ValueError('Use strictly positive values of long common stocks')
    h['quarter'] = h.date.dt.to_period('Q').astype(str)
    if h.groupby(['quarter','fund']).date.nunique().max() > 1:
        raise ValueError('One report date per fund per quarter is required')
    for quarter, part in h.groupby('quarter'):
        for measure, keys in [('stock',['stock']), ('group',['size','industry'])]:
            truth = np.full((len(names), len(names)), np.nan)
            for _, day in part.groupby('date'):
                total = day.groupby('fund').value.sum()
                good = day.loc[day[keys].apply(lambda col: col.str.strip().ne('')).all(axis=1)]
                if good.empty:
                    continue
                values = good.groupby(['fund']+keys).value.sum().unstack(keys, fill_value=0)
                known = values.sum(axis=1)
                use = values.loc[known >= .8*total.reindex(known.index)]
                if len(use) < 2:
                    continue
                idx = pd.Index(names).get_indexer(use.index)
                truth[np.ix_(idx, idx)] = overlap(use.div(use.sum(axis=1), axis=0).values)
            if np.isfinite(truth).any():
                yield quarter, measure, truth


def shortlist(s, h, n):
    """Expected overlap under random tie breaking at the cutoff."""
    n = min(n,len(s))
    cutoff = np.sort(s)[-n]
    above = s > cutoff
    return (h[above].sum()+(n-above.sum())*h[s == cutoff].mean())/n


def ranking(p, key):
    results = []
    for _, g in directions(p).groupby('left'):
        h = g.truth.to_numpy().round(12)
        s = g[key].to_numpy().round(12)
        i, j = np.where(h[:,None] > h)
        if not len(i):
            continue
        accuracy = ((s[i]>s[j])+.5*(s[i]==s[j])).mean()
        rho = np.corrcoef(rankdata(h),rankdata(s))[0,1] if np.ptp(s)>0 else 0.
        results.append([100*accuracy, rho, *(100*shortlist(s,h,n) for n in (3,5,10)),
                        100*shortlist(-s,h,1)])
    if not results:
        return None
    keys = ['accuracy_pct','spearman','top3_pct','top5_pct','top10_pct','bottom1_pct']
    return dict(method=key, funds=len(results), pairs=len(p),
                **dict(zip(keys, np.mean(results,axis=0))))


def forecasts(train, test):
    """Section 5. Fit only historical development pairs, never later targets."""
    models = {'mean':[], 'pm':['pm'], 'corr':['corr']}
    if set(FIVE) <= set(train) and set(FIVE) <= set(test):
        models.update(sharpe=['sharpe'], five=FIVE, five_pm=FIVE+['pm'])
    for label, features in models.items():
        x = np.column_stack([np.ones(len(train)), train[features].values])
        xt = np.column_stack([np.ones(len(test)), test[features].values])
        coef, _, rank, _ = np.linalg.lstsq(x, train.truth, rcond=None)
        if rank < x.shape[1] or len(x) <= rank:
            raise ValueError('Need more independent historical pairs for '+label)
        pred = np.clip(xt@coef, 0, 1)
        yield label, pred, dict(zip(['intercept']+features,coef))
