from prepare import *
import zipfile
from concurrent.futures import ProcessPoolExecutor
qq=['2025q1','2025q2','2025q3','2026q1','2026q2']
bmk={'S000004347':'IWB','S000004344':'IWM','S000004338':'IWR','S000026553':'IWL'}
def extract(q):
    sub=table(q,'SUBMISSION')
    inf=table(q,'FUND_REPORTED_INFO',['ACCESSION_NUMBER','SERIES_ID','SERIES_NAME'])
    names=dict(zip(reg.SERIES_ID,reg.fund)) | bmk
    d=inf.merge(sub,on='ACCESSION_NUMBER')
    d['fund']=d.SERIES_ID.map(names)
    d=d.dropna(subset=['fund'])
    for col in ['FILING_DATE','REPORT_DATE']:
        d[col]=pd.to_datetime(d[col],format='%d-%b-%Y')
    d=d[d.REPORT_DATE.dt.to_period('Q').astype(str).isin(['2025Q1','2025Q2','2026Q1'])]
    acc=set(d.ACCESSION_NUMBER.str.encode('ascii'))
    d.to_csv(root/f'{q}_sel.csv',index=False)
    with zipfile.ZipFile(root/(q+'.zip')) as z, z.open('FUND_REPORTED_HOLDING.tsv') as f, (root/f'{q}_hold.tsv').open('wb') as g:
        g.write(next(f))
        for row in f:
            if row[:20] in acc:
                g.write(row)
    print(q,len(d),flush=True)
def load(q):
    d=pd.read_csv(root/f'{q}_sel.csv')
    h=pd.read_csv(root/f'{q}_hold.tsv',sep='\t',dtype=str,quoting=csv.QUOTE_NONE,keep_default_na=False)
    return d,h
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(extract,qq))
