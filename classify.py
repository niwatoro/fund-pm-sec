"""N-PORT long common stocks and approximated size / FF49 labels."""
from extract import qq, load, home, root, funds, bmk
import pandas as pd
import numpy as np
import json, re, csv, zipfile

def industry_codes():
    with zipfile.ZipFile(root/'sic.zip') as z:
        data=z.read(z.namelist()[0]).decode('latin-1')
    mapping={}
    for line in data.splitlines():
        h=re.match(r'^\s*(\d{1,2})\s+(\w+)',line)
        if h:
            code=h[2]
        m=re.match(r'^\s*(\d{4})-(\d{4})',line)
        if m:
            for i in range(int(m[1]),int(m[2])+1):
                mapping[i]=code
    return mapping

def match(year):
    # Use N-PORT stock ticker reports as a bridge. Require a unique plurality.
    links=pd.read_csv(root/f'links{year}.tsv',sep='\t',dtype=str,keep_default_na=False,quoting=csv.QUOTE_NONE)
    links['ticker']=links.ticker.str.strip().str.upper().str.replace(r' US( EQUITY)?$','',regex=True).str.replace(r'[./]','-',regex=True)
    links=links[links.ticker.str.fullmatch(r'[A-Z][A-Z0-9-]{0,7}')]
    counts=links.groupby(['cusip','ticker']).size().rename('votes').reset_index()
    top=counts[counts.votes==counts.groupby('cusip').votes.transform('max')]
    top=top[~top.cusip.duplicated(keep=False)]
    tickers=pd.DataFrame(json.loads((root/'tickers.json').read_text())).T.rename(columns={'cik_str':'cik'})
    tickers['cik']=tickers.cik.astype(int)
    tickers=tickers[~tickers.ticker.duplicated(keep=False)]
    subs=[]
    for suffix in [str(1999+year)+'q4',str(year)]:
        with zipfile.ZipFile(root/f'fin{suffix}.zip') as z:
            sub=pd.read_csv(z.open('sub.txt'),sep='\t',quoting=csv.QUOTE_NONE,encoding='latin-1',
                      usecols=['cik','sic','filed','name','instance']).dropna(subset=['sic'])
        subs.append(sub)
    sub=pd.concat(subs).sort_values('filed').drop_duplicates('cik',keep='last')
    meta=top.merge(tickers,on='ticker').merge(sub,on='cik')
    # Historical XBRL prefix for a missing or renamed registration, only if unambiguous
    sub['ticker']=sub.instance.str.extract(r'^([a-zA-Z]{1,5})-\d{8}')[0].str.upper()
    alt=top[~top.cusip.isin(meta.cusip)].merge(sub[~sub.ticker.duplicated(keep=False)],on='ticker')
    alt['title']=alt.name
    meta=pd.concat([meta,alt],ignore_index=True)
    meta['industry']=meta.sic.map(industry_codes())
    return meta.set_index('cusip')

def build():
    loaded=[load(q) for q in qq]
    sel=pd.concat([x for x,_ in loaded],ignore_index=True)
    sel['quarter']=pd.to_datetime(sel.REPORT_DATE).dt.to_period('Q').astype(str)
    sel=sel.sort_values(['FILING_DATE','ACCESSION_NUMBER']).drop_duplicates(['fund','quarter'],keep='last')
    h=pd.concat([x for _,x in loaded],ignore_index=True)
    h=h[(h.ASSET_CAT=='EC')&(h.PAYOFF_PROFILE=='Long')].copy()
    h['value']=pd.to_numeric(h.CURRENCY_VALUE,errors='raise')
    h=h[h.value>0].merge(sel[['ACCESSION_NUMBER','quarter','REPORT_DATE','fund']],on='ACCESSION_NUMBER')
    h['stock']=h.ISSUER_CUSIP.where(h.ISSUER_CUSIP.str.fullmatch('[0-9A-Z*@#]{8}[0-9]') &
                       ~h.ISSUER_CUSIP.isin(['000000000','999999999','111111111','123456789']),'')
    h=h.rename(columns={'REPORT_DATE':'date'})
    for yr in (25,26):
        df=h[h.date.str.startswith(f'20{yr}')].copy()
        out=home/f'dec{1999+yr}'
        sel[sel.REPORT_DATE.str.startswith(f'20{yr}')].to_csv(out/'holdings_sources.csv',index=False)
        meta=match(yr)
        pieces=[]
        for quarter,part in df.groupby('quarter'):
            # Russell 1000 excluding Russell Midcap = large. Prefer Midcap over Top 200 ambiguity.
            labels={}
            for symbol,label in [('IWM','Small'),('IWB','Large'),('IWL','Large'),('IWR','Mid')]:
                codes=part.loc[part.fund==symbol,'stock']
                labels.update(dict.fromkeys(codes,label))
            labels.pop('',None)
            port=part[part.fund.isin(funds.fund)].copy()
            port['industry']=port.stock.map(meta.industry)
            port['size']=port.stock.map(labels)
            port['value']=port.value/port.groupby('fund').value.transform('sum')
            pieces.append(port[['fund','date','stock','value','size','industry']])
            matched=port[port['size'].notna()&port.industry.notna()]
            print(quarter, 'total',port.fund.nunique(),'80% groups', (matched.groupby('fund').value.sum()>=.8).sum())
            print('Unmatched SIC by weight',port[port.industry.isna()].groupby('ISSUER_NAME').value.sum().nlargest(7))
        allh=pd.concat(pieces)
        allh.to_csv(out/'holdings.csv',index=False)
        meta[meta.index.isin(allh.stock)].to_csv(out/'industry_crosswalk.csv')

if __name__=='__main__':
    build()
