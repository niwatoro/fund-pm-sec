from pathlib import Path
from run import load_inputs
from model import fit, Config, split_rhat, infer
import numpy as np
from threadpoolctl import threadpool_limits
import time, sys

if __name__=='__main__':
    with threadpool_limits(limits=1):
        yr=sys.argv[1]
        k={'2024':11,'2025':8}[yr]
        start=time.time()
        f,r,etfs=load_inputs(Path('dec'+yr),'')
        warm='--warm' in sys.argv
        data=Path(('warm' if warm else 'fit')+yr)
        init=None
        if warm:
            with np.load(Path('fit'+yr)/'model.npz') as old:
                idx=int(old['ll'].argmax())
                init=[old[key][idx] for key in ('tau','a','logrho','q')]
        data.mkdir(exist_ok=True)
        cfg=Config.paper()
        dev=f.query("split=='dev'").fund
        test=f.query("split=='test'").fund
        print(len(dev),len(test),flush=True)
        post=fit(r[dev].values.T,k,cfg,2026+k+100*warm,init)
        print('fit',time.time()-start,post['acceptance'],split_rhat(post),flush=True)
        np.savez_compressed(data/'model.npz',**post,months=np.array(r.index.astype(str),dtype=str),dev=np.array(dev,dtype=str))
        draws,acc=infer(r[test].values.T,post,cfg,22026)
        np.savez_compressed(data/'samples.npz',tau=draws,funds=np.array(test,dtype=str),acceptance=acc)
        print('done',time.time()-start,acc,flush=True)
