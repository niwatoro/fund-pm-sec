from pathlib import Path
import zipfile
from concurrent.futures import ProcessPoolExecutor
def extract_ids(year):
    root=Path('raw')
    q=f'20{year}q2'
    dst=root/f'id{year}.tsv'
    if not dst.exists():
        with zipfile.ZipFile(root/(q+'.zip')) as z, z.open('IDENTIFIERS.tsv') as f, dst.open('wb') as g:
            for line in f:
                cells=line.split(b'\t')
                if len(cells)>3 and cells[3]:
                    g.write(cells[0]+b'\t'+cells[3]+b'\n')
    ticks={x.split(b'\t')[0]:x.rstrip().split(b'\t')[-1] for x in dst.open('rb')}
    with zipfile.ZipFile(root/(q+'.zip')) as z, z.open('FUND_REPORTED_HOLDING.tsv') as f, (root/f'links{year}.tsv').open('wb') as g:
        g.write(b'cusip\tticker\n')
        for row in f:
            key=row[21:row.find(b'\t',21)]
            if key in ticks:
                item=row.split(b'\t')
                if item[14]==b'EC' and len(item[5])==9 and item[5]!=b'999999999':
                    g.write(item[5]+b'\t'+ticks[key]+b'\n')
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(extract_ids,['25','26']))
