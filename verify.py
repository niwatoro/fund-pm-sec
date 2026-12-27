"""Consistency checks on the archived real-data results."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation import ranking, directions
from run import load_inputs
from scipy.stats import spearmanr

def check():
    rows=[]
    for year,k,ntrain,ntest,quarters in [
        (2024,11,145,173,['2025Q1','2025Q2']),(2025,8,144,155,['2026Q1'])]:
        base=Path(f'dec{year}')
        fit=Path(f'fit{year}')
        warm=Path(f'warm{year}')
        f,panel,etf=load_inputs(base,'')
        assert panel.shape==(30,ntrain+ntest) and etf.shape==(20,30)
        assert len(f.query("split=='dev'"))==ntrain
        assert len(f.query("split=='test'"))==ntest
        audit=pd.read_csv(base/'filings.csv')
        dates=pd.to_datetime(audit.FILING_DATE)
        assert (dates<=pd.Timestamp(year,12,31)).all()
        assert (pd.Timestamp(year,12,31)-pd.to_datetime(audit.REPORT_DATE)).dt.days.min()>=60
        metrics=pd.read_csv(fit/'test/metrics.csv')
        other=pd.read_csv(warm/'test/metrics.csv')
        w=pd.read_csv(fit/'test/memberships.csv',index_col=0)
        assert w.shape==(ntest,k) and np.allclose(w.sum(axis=1),1)
        sim=pd.read_csv(fit/'test/similarity.csv',index_col=0)
        assert np.allclose(sim,sim.T) and np.allclose(np.diag(sim),1)
        assert sim.min().min()>=0 and sim.max().max()<=1
        for q in quarters:
            for kind in ['stock','group']:
                p=pd.read_csv(fit/f'test/check_{q}_{kind}.csv')
                m=metrics[(metrics.quarter==q)&(metrics.measure==kind)].set_index('method')
                alt=other[(other.quarter==q)&(other.measure==kind)].set_index('method')
                assert np.isclose(ranking(p,'pm')['accuracy_pct'],m.loc['pm','accuracy_pct'])
                assert np.allclose([sim.loc[a,b] for a,b in zip(p.left,p.right)],p.pm)
                assert (p.truth.between(0,1)).all()
                if kind=='stock':
                    assert len(p)=={'2025Q1':4128,'2025Q2':3623,'2026Q1':3163}[q]
                d=directions(p)
                alt_sim=pd.read_csv(warm/'test/similarity.csv',index_col=0)
                d['alternate']=[alt_sim.loc[a,b] for a,b in zip(d.left,d.right)]
                corr=[spearmanr(g.pm,g.alternate).statistic for _,g in d.groupby('left') if len(g)>1]
                best=[g.iloc[g.pm.argmax()].right==g.iloc[g.alternate.argmax()].right
                      for _,g in d.groupby('left') if len(g)>1]
                rows.append(dict(quarter=q,measure=kind,pairs=len(p),eligible=m.loc['pm','eligible'],
                        scored=m.loc['pm','funds'],pm=m.loc['pm','accuracy_pct'],corr=m.loc['corr','accuracy_pct'],
                        sharpe=m.loc['sharpe','accuracy_pct'],warm_pm=alt.loc['pm','accuracy_pct'],
                        rank_agreement=np.mean(corr),same_top1_pct=np.mean(best)*100))
    result=pd.DataFrame(rows)
    print(result.round(3).to_string(index=False))
    result.to_csv('summary.csv',index=False)
if __name__=='__main__':
    check()
