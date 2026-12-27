"""Command line workflow for arXiv:2612.41277. See README.md."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import helmert
from threadpoolctl import threadpool_limits

from model import Config, fit, infer, marginal_waic, similarity, split_rhat
from evaluation import pairs, directions, holdings, ranking, scores, forecasts


def read_panel(file):
    with file.open(encoding='utf-8-sig', newline='') as source:
        columns = next(csv.reader(source), [])
    if len(columns)<2 or len(columns)!=len(set(columns)) or not all(c.strip() for c in columns):
        raise ValueError(f'{file}: need unique, nonempty series names')
    df = pd.read_csv(file, dtype=str, keep_default_na=False)
    if df.columns[0] != 'month' or not df.month.str.fullmatch(r'\d{4}-\d{2}').all():
        raise ValueError(f'{file}: first column must be month (YYYY-MM)')
    dates = pd.PeriodIndex(df.pop('month'),freq='M')
    if len(dates)<3 or not dates.equals(pd.period_range(dates[0],periods=len(dates),freq='M')):
        raise ValueError(f'{file}: months must be consecutive, unique and ascending')
    df.index = dates
    df = df.astype(float)
    if not np.isfinite(df.values).all() or (df.std() < 1e-10).any():
        raise ValueError(f'{file}: non-finite or constant returns')
    return df


def load_inputs(folder, prefix, decimal=False):
    f = pd.read_csv(folder/'funds.csv', dtype=str, keep_default_na=False)
    if not {'fund','family','split'} <= set(f) or f.fund.duplicated().any():
        raise ValueError('Need unique fund IDs and columns fund,family,split')
    if (f.fund.str.strip()=='').any() or (f.family.str.strip()=='').any():
        raise ValueError('Empty fund or family')
    if not set(f.split) <= {'dev','test'} or f.groupby('family').split.nunique().max()>1:
        raise ValueError('Use dev/test, and keep whole families in a single split')
    ret = read_panel(folder/(prefix+'returns.csv'))
    # Historical coverage can differ. Use a union roster, selecting available funds.
    if not set(ret.columns) <= set(f.fund):
        raise ValueError('Unknown funds in returns.csv')
    f = f[f.fund.isin(ret.columns)].copy()
    if 'dev' not in set(f.split):
        raise ValueError('Development funds required')
    file = folder/(prefix+'etfs.csv')
    etfs = None
    scale = 100 if decimal else 1
    if file.exists():
        data = read_panel(file)
        if not data.index.equals(ret.index) or len(data.columns)<2:
            raise ValueError('Supply at least two ETFs over the same months')
        etfs = data.values.T*scale
    return f, ret*scale, etfs


def train(x, klist, cfg, seed, particles, out):
    best, table, chosen = np.inf, [], None
    for k in klist:
        print(f'Fitting K={k}, N={len(x)}, J={x.shape[1]}',flush=True)
        post = fit(x, k, cfg, seed+k)
        if len(klist)==1:
            return post
        value, ess = marginal_waic(x, post, particles, seed+k+10000)
        table.append(dict(k=k,waic_m=value,particle_ess_p10=ess,**split_rhat(post)))
        if value<best:
            best, chosen = value, post
    pd.DataFrame(table).to_csv(out/'selection.csv',index=False)
    if min(t['particle_ess_p10'] for t in table)<20:
        print('WARNING: low integration ESS. Increase --particles and recheck K.')
    return chosen


def save_sample(out, names, fam, draws, x, etfs):
    cols = [f'P{j+1}' for j in range(draws.shape[-1])]
    for tag, matrix in [('memberships',draws.mean(axis=0)),
                        ('p05',np.quantile(draws,.05,axis=0)),
                        ('p95',np.quantile(draws,.95,axis=0))]:
        pd.DataFrame(matrix,index=names,columns=cols).to_csv(out/(tag+'.csv'),index_label='fund')
    pm = similarity(draws)
    pd.DataFrame(pm,index=names,columns=names).to_csv(out/'similarity.csv',index_label='fund')
    if len(set(fam))<2:
        print('Only one family: no eligible cross-family pairs')
        return None
    table = pairs(names, fam, scores(x, pm, etfs))
    table.to_csv(out/'pairs.csv',index=False)
    peers = directions(table).sort_values(['left','pm','right'],ascending=[True,False,True])
    peers.insert(1,'rank',peers.groupby('left').pm.rank(ascending=False,method='min').astype(int))
    peers.to_csv(out/'ranking.csv',index=False)
    return table


def workflow(args):
    cfg = Config.paper() if args.paper else Config()
    history = args.history_k is not None
    windows = {}
    for prefix in (['old_', ''] if history else ['']):
        windows[prefix] = load_inputs(args.data,prefix,args.decimal)
    if history and windows['old_'][1].index[-1] >= windows[''][1].index[0]:
        raise ValueError('Historical and current windows must not overlap')
    if history:
        file = args.data/'old_holdings.csv'
        dates = pd.to_datetime(pd.read_csv(file, usecols=['date']).date, format='%Y-%m-%d')
        if (dates.nunique()!=1 or dates.isna().any() or
                dates.dt.to_period('M').max() > windows[''][1].index[-1]):
            raise ValueError('Use a single historical holdings date within the cutoff')
    calibration = {}
    for prefix, (f,ret,etfs) in windows.items():
        stage = args.out/('history' if prefix else 'current')
        stage.mkdir(parents=True,exist_ok=True)
        dev = f.loc[f.split=='dev','fund'].values
        klist = args.history_k if prefix else args.k
        seed = args.seed+int(bool(prefix))*1000
        post = train(ret[dev].values.T, klist, cfg, seed, args.particles, stage)
        k = post['a'].shape[1]
        info = dict(config=asdict(cfg),seed=seed,fit_seed=seed+k,k=k,
                    acceptance=post['acceptance'].tolist(),split_rhat=split_rhat(post))
        if max(info['split_rhat'].values()) > 1.05:
            print('WARNING: elevated split R-hat. Inspect diagnostics and use longer runs.')
        np.savez_compressed(stage/'model.npz',**post,months=ret.index.astype(str).to_numpy(dtype=str),
                            dev=dev.astype(str))
        profiles = post['beta'].mean(axis=0)@helmert(len(ret))
        pd.DataFrame(profiles.T,index=ret.index,columns=[f'P{i+1}' for i in range(k)]).to_csv(
            stage/'profiles.csv',index_label='month')
        for split in (['dev'] if prefix else ['dev','test']):
            group = f[f.split==split]
            if group.empty:
                continue
            out = stage/split
            out.mkdir(exist_ok=True)
            names, fam = group.fund.values, group.family.values
            x = ret[names].values.T
            if split=='dev':
                draws = post['tau']
            else:
                draws, info['test_acceptance'] = infer(x,post,cfg,seed+20000)
                np.savez_compressed(out/'samples.npz', tau=draws, funds=names.astype(str))
            table = save_sample(out,names,fam,draws,x,etfs)
            file = args.data/(prefix+'holdings.csv')
            if table is None:
                continue
            if not prefix and calibration:
                for measure, past in calibration.items():
                    predicted = table[['left','right']].copy()
                    coefficients = {}
                    for label, pred, coef in forecasts(past,table):
                        predicted[label] = pred
                        coefficients[label] = coef
                    predicted.to_csv(out/f'forecast_{measure}.csv',index=False)
                    (out/f'ols_{measure}.json').write_text(json.dumps(coefficients,indent=2))
            if not file.exists():
                continue
            hnames = set(pd.read_csv(file,dtype=str,keep_default_na=False,usecols=['fund']).fund)
            if not hnames.intersection(names):
                continue
            metrics, errors = [], []
            for quarter, measure, truth in holdings(file,names,ret.index[-1]):
                p = pairs(names,fam,{'truth':truth}).dropna().merge(table,on=['left','right'])
                if p.empty:
                    continue
                p.to_csv(out/f'check_{quarter}_{measure}.csv',index=False)
                if prefix:
                    calibration[measure] = p
                    continue
                for key in table.columns[2:]:
                    stats = ranking(p,key)
                    if stats:
                        metrics.append(dict(quarter=quarter,measure=measure,**stats))
                if measure in calibration:
                    past = calibration[measure]
                    ids = set(past.left)|set(past.right)
                    keys = set(zip(past.left,past.right))
                    masks = {'held_out':np.ones(len(p),dtype=bool)} if split=='test' else {
                        'same_pairs':np.array([ab in keys for ab in zip(p.left,p.right)]),
                        'other_dev':~p.left.isin(ids)&~p.right.isin(ids)}
                    for label,pred,_ in forecasts(past,p):
                        for scope,mask in masks.items():
                            if not np.any(mask):
                                continue
                            e = 100*(pred-p.truth.values)[mask]
                            errors.append(dict(quarter=quarter,measure=measure,scope=scope,
                                model=label,pairs=len(e),rmse_pp=np.sqrt((e*e).mean()),mae_pp=np.abs(e).mean()))
            if metrics:
                pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
            if errors:
                pd.DataFrame(errors).to_csv(out/'errors.csv',index=False)
        if prefix and not calibration:
            raise ValueError('Need usable old_holdings.csv for historical development pairs')
        (stage/'diagnostics.json').write_text(json.dumps(info,indent=2))
    print('Outputs:',args.out.resolve())


def klist(value):
    ks = sorted(set(map(int,value.split(','))))
    if not ks or ks[0]<2:
        raise argparse.ArgumentTypeError('Use e.g. 3 or 2,3,4')
    return ks


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('dec2025'))
    p.add_argument('--out',type=Path,default=Path('result'))
    p.add_argument('--k',type=klist,required=True,help='K, or comma-separated WAICm candidates')
    p.add_argument('--history-k',type=klist,help='enable historical OLS calibration')
    p.add_argument('--paper',action='store_true',help='paper MCMC draw counts')
    p.add_argument('--decimal',action='store_true',help='returns are decimal fractions')
    p.add_argument('--particles',type=int,default=4096)
    p.add_argument('--seed',type=int,default=2026)
    args = p.parse_args()
    if args.particles<2 or args.seed<0:
        p.error('Invalid particle count or seed')
    if args.out.exists() and any(args.out.iterdir()):
        p.error('Choose an empty output directory with --out')
    return args


if __name__=='__main__':
    with threadpool_limits(limits=1):
        workflow(parse())
