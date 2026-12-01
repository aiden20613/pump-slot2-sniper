"""production cache (learner/fac_daily.py) vs the research's tables (research29 = scratch/protect/fac copy) on common launches."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/learner/fac')
from wf import TRALL  # noqa: E402
A = '/root/aiden-bot/pipeline-fac/cache'; B = '/root/aiden-bot/pipeline-fac/research29'
out = []
for name, cols in (('labels', ['fac', 'vis', 'rug']), ('traces', TRALL + ['c_w_known']), ('feats2', None), ('feats', None)):
    a = pd.read_parquet(f'{A}/{name}.parquet'); b = pd.read_parquet(f'{B}/{name}.parquet')
    if name == 'feats':
        a = a[~a.recreated]; b = b[~b.recreated]
    a = a.drop_duplicates('mint').set_index('mint'); b = b.drop_duplicates('mint').set_index('mint')
    if cols is None:
        cols = [c for c in b.columns if c not in ('mid', 'mint', 'ts', 'day', 'order', 'recreated', 'name', 'symbol', 'k_nm', 'k_sy', 'gap') and b[c].dtype.kind in 'fiub']
    common = b.index.intersection(a.index)
    a = a.loc[common]; b = b.loc[common]
    bad = []
    for c in cols:
        x = a[c].to_numpy(float); y = b[c].to_numpy(float)
        eq = np.isclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True)
        if eq.mean() < 1: bad.append(f'{c} {eq.mean()*100:.4f}%')
    out.append(f'{name}: {len(common)} common launches; columns not 100% equal: {bad if bad else "none"}')
print('\n'.join(out))
