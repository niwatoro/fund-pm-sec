"""Optional rebuild of raw files. Run from a fresh working directory."""
import os, sys, subprocess
from download import download,base
from registry import urls
from pathlib import Path

if __name__=='__main__':
    if not os.getenv('SEC_USER_AGENT'):
        sys.exit('Please set SEC_USER_AGENT to your name and contact email for SEC access.')
    download('https://www.sec.gov/files/investment/data/other/investment-company-series-'+urls[2022],base/'2022.csv')
    download('https://www.sec.gov/files/company_tickers.json',base/'tickers.json')
    download('https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes49.zip',base/'sic.zip')
    for q,tag in [('2024q4','2024q4'),('2025q1','25'),('2025q4','2025q4'),('2026q1','26')]:
        download(f'https://www.sec.gov/files/dera/data/financial-statement-data-sets/{q}.zip',base/f'fin{tag}.zip')
    quarters=[f'{y}q{q}' for y in range(2022,2027) for q in range(1,5) if 20221<y*10+q<=20262]
    def run(name,*args):
        subprocess.run([sys.executable,str(Path(__file__).with_name(name)),*args],check=True)
    run('download.py',*quarters)
    for script in ['prepare.py','extract.py','ids.py','classify.py']:
        run(script)
