"""Cache SEC N-PORT tables via HTTP Range; only retrieve holdings when needed."""
import os, subprocess, zipfile, concurrent.futures, time, sys
from pathlib import Path
base = Path('raw')
base.mkdir(exist_ok=True)
def download(url, path, interval=None):
    if path.exists():
        return
    tmp = path.with_suffix(path.suffix+'.tmp')
    cmd = ['curl','-fSsL','--max-time','300','--retry','2','-o',str(tmp)]
    if interval:
        cmd += ['--range',interval]
    if os.getenv('SEC_USER_AGENT'):
        cmd += ['-A',os.environ['SEC_USER_AGENT']]
    subprocess.run(cmd+[url],check=True)
    tmp.replace(path)
    time.sleep(.4)

def get(quart):
    url = f'https://www.sec.gov/files/dera/data/form-n-port-data-sets/{quart}_nport.zip'
    p = base/(quart+'.zip')
    full = quart in ['2025q1','2025q2','2025q3','2026q1','2026q2']
    if not p.exists():
        if full:
            download(url,p)
        else:
            t = p.with_suffix('.tail')
            h = p.with_suffix('.head')
            download(url,t,'-65536')
            with zipfile.ZipFile(t) as z:
                start = -min(m.header_offset for m in z.infolist())
                end = max(m.header_offset+start+m.compress_size+1024 for m in z.infolist()
                        if Path(m.filename).name.upper() in ['MONTHLY_TOTAL_RETURN.TSV','SUBMISSION.TSV','FUND_REPORTED_INFO.TSV'])
            download(url,h,f'0-{end}')
            with p.open('wb') as out:
                out.write(h.read_bytes())
                out.seek(start)
                out.write(t.read_bytes())
    with zipfile.ZipFile(p) as z:
        for m in z.infolist():
            stem=Path(m.filename).stem.upper()
            if stem in ['MONTHLY_TOTAL_RETURN','SUBMISSION','FUND_REPORTED_INFO']:
                (base/(quart+'_'+stem+'.tsv')).write_bytes(z.read(m))
    print('ok',quart,flush=True)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(get,sys.argv[1:]))
