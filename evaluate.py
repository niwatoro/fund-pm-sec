"""Re-evaluate saved samples against out-of-window SEC holdings."""
from run import *
import sys

def evaluate(yr,mode):
    base=Path('dec'+yr)
    cfg=Config.paper()
    where=Path(mode+yr)
    out=where/'test'
    out.mkdir(exist_ok=True)
    f,r,etfs=load_inputs(base,'')
    cohort=f[f.split=='test']
    names,fam=cohort.fund.values,cohort.family.values
    with np.load(where/'model.npz') as p:
        post={key:p[key] for key in p.files}
    if not (where/'samples.npz').exists():
        draws,acc=infer(r[names].values.T,post,cfg,22026)
        np.savez_compressed(where/'samples.npz',tau=draws,funds=names.astype(str),acceptance=acc)
    with np.load(where/'samples.npz') as p:
        draws=p['tau']
        acc=float(p['acceptance'])
        assert np.array_equal(names,p['funds'])
    assert np.array_equal(r.index.astype(str),post['months'])
    assert np.array_equal(post['dev'],f[f.split=='dev'].fund)
    cols=[f'P{i+1}' for i in range(draws.shape[2])]
    info=dict(config=asdict(cfg),fit_seed=2026+len(cols)+100*(mode=='warm'),
              seed=2026,test_acceptance=acc,acceptance=post['acceptance'].tolist(),
              split_rhat=split_rhat(post),ll_chain_means=post['ll'].reshape(4,-1).mean(axis=1).tolist())
    (where/'diagnostics.json').write_text(json.dumps(info,indent=2))
    profiles=post['beta'].mean(axis=0)@helmert(len(r))
    pd.DataFrame(profiles.T,index=r.index,columns=cols).to_csv(where/'profiles.csv',index_label='month')
    pd.DataFrame(post['tau'].mean(axis=0),index=post['dev'],columns=cols).to_csv(where/'dev_weights.csv',index_label='fund')
    pred=save_sample(out,names,fam,draws,r[names].values.T,etfs)
    for i,part in enumerate(np.split(draws,4)):
        pred['chain'+str(i+1)]=pairs(names,fam,{'pm':similarity(part)}).pm
    metrics=[]
    for quarter,measure,truth in holdings(base/'holdings.csv',names,r.index[-1]):
        data=pairs(names,fam,{'truth':truth}).dropna().merge(pred,on=['left','right'])
        data.to_csv(out/f'check_{quarter}_{measure}.csv',index=False)
        for key in ['pm','corr','sharpe','signed','random','chain1','chain2','chain3','chain4']:
            m=ranking(data,key)
            metrics.append(dict(quarter=quarter,measure=measure,eligible=len(set(data.left)|set(data.right)),**m))
        print(mode,yr,quarter,measure,len(data),[round(x['accuracy_pct'],2) for x in metrics[-9:]],flush=True)
    pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        evaluate(*sys.argv[1:])
