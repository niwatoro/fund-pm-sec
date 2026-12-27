"""Quick ranking lookup and inference with saved shared parameters."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from model import Config, infer, similarity
from run import read_panel


def lookup(fund, result='fit2025', split='test', n=5):
    rows = pd.read_csv(Path(result)/split/'ranking.csv',
                       dtype={'left':str,'right':str},keep_default_na=False)
    group = rows.loc[rows.left==fund, ['rank','right','pm','corr']]
    if group.empty:
        raise KeyError(f'No eligible peers for {fund} in {split}')
    return group.head(n).reset_index(drop=True)


def new_funds(file, result='fit2025', decimal=False, seed=None):
    """Compare a new group over the trained months, without refitting.
    Input is a returns panel for new funds only. No family filtering here.
    """
    root = Path(result)
    info = json.loads((root/'diagnostics.json').read_text())
    cfg = Config(**info['config'])
    if seed is None:
        seed = info['seed']+20000
    panel = read_panel(Path(file))
    with np.load(root/'model.npz', allow_pickle=False) as archive:
        post = {k:archive[k] for k in archive.files}
    if list(panel.index.astype(str)) != list(post['months']):
        raise ValueError('Calendar months must match the saved model')
    if set(panel.columns).intersection(post['dev']):
        raise ValueError('Supply only new funds')
    draws, _ = infer(panel.values.T*(100 if decimal else 1),post,cfg,seed)
    names = panel.columns
    styles = [f'P{j+1}' for j in range(draws.shape[2])]
    return (pd.DataFrame(draws.mean(axis=0),index=names,columns=styles),
            pd.DataFrame(similarity(draws),index=names,columns=names))


if __name__=='__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fund',nargs='?',default='FSELX')
    p.add_argument('--result',default='fit2025')
    p.add_argument('--split',choices=['test'],default='test')
    args = p.parse_args()
    print(lookup(args.fund,args.result,args.split).to_string(index=False))
