"""Build article samples from SEC public filings. Run from parent of raw/."""
from pathlib import Path
import pandas as pd
import numpy as np
import csv
home=Path(__file__).resolve().parent
root=Path('raw')
funds=pd.read_csv(home/'funds.csv')
etfs="IWF IWD IWP IWS IWO IWN BIL IXUS QQQ VNQ XLB XLE XLF XLI XLK XLP XLU XLV XLY SOXX".split()
reg=pd.read_csv(root/'2022.csv',encoding='latin-1',dtype=str)
reg=reg.rename(columns={'Class Ticker':'fund','Class ID':'CLASS_ID','Series ID':'SERIES_ID'})
reg=reg[reg.fund.isin(list(funds.fund)+etfs)][['fund','CLASS_ID','SERIES_ID','Series Name','Class Name']]
assert len(reg)==345 and reg.fund.is_unique and reg.CLASS_ID.is_unique
reg.to_csv(home/'registry.csv',index=False)
def table(q,key,cols=None):
    return pd.read_csv(root/f'{q}_{key}.tsv',sep='\t',dtype=str,quoting=csv.QUOTE_NONE,usecols=cols,keep_default_na=False)
def collect(q):
    sub=table(q,'SUBMISSION')
    inf=table(q,'FUND_REPORTED_INFO',['ACCESSION_NUMBER','SERIES_ID','SERIES_NAME'])
    ret=table(q,'MONTHLY_TOTAL_RETURN')
    df=reg.merge(ret,on='CLASS_ID').merge(inf,on=['ACCESSION_NUMBER','SERIES_ID'])
    qq=inf[inf.SERIES_NAME.str.upper()=='INVESCO QQQ TRUST, SERIES 1'].merge(ret,on='ACCESSION_NUMBER')
    qq['fund']='QQQ'
    d=pd.concat([df,qq]).merge(sub,on='ACCESSION_NUMBER')
    for col in ['FILING_DATE','REPORT_DATE']:
        d[col]=pd.to_datetime(d[col],format='%d-%b-%Y')
    return d
def window(allrows,year):
    dt=pd.Timestamp(year,12,31)
    out=home/f'dec{year}'
    out.mkdir(exist_ok=True)
    months=pd.period_range(f'{year-2}-03',periods=30,freq='M')
    ok=allrows[(allrows.FILING_DATE<=dt)&(allrows.REPORT_DATE<=dt-pd.Timedelta(days=60))].copy()
    tmp=[]
    for j in range(1,4):
        x=ok[['fund','CLASS_ID','SERIES_ID','ACCESSION_NUMBER','FILING_DATE','REPORT_DATE']].copy()
        x['month']=x.REPORT_DATE.dt.to_period('M')+(j-3)
        x['pct']=pd.to_numeric(ok['MONTHLY_TOTAL_RETURN'+str(j)],errors='coerce')
        tmp.append(x[x.month.isin(months)])
    audit=pd.concat(tmp).sort_values(['FILING_DATE','ACCESSION_NUMBER']).drop_duplicates(['month','fund'],keep='last')
    panel=audit.pivot(index='month',columns='fund',values='pct').reindex(index=months,columns=[*funds.fund,*etfs])
    panel.index.name='month'
    panel.isna().sum().rename('missing').to_csv(out/'missing.csv')
    ok=panel.dropna(axis=1)
    use=funds[funds.fund.isin(ok.columns)]
    print(year,use.groupby('split').size(),list(panel.columns[panel.isna().any()]),flush=True)
    print('etf missing',panel[etfs].isna().sum().loc[lambda s:s>0])
    audit.to_csv(out/'filings.csv',index=False)
    funds.to_csv(out/'funds.csv',index=False)
    ok[use.fund].to_csv(out/'returns.csv')
    ok[[e for e in etfs if e in ok]].to_csv(out/'etfs.csv')
if __name__=='__main__':
    quarters=[str(x).lower() for x in pd.period_range('2022Q2','2025Q4',freq='Q')]
    allrows=pd.concat([collect(q) for q in quarters],ignore_index=True)
    for year in (2024,2025):
        window(allrows,year)
