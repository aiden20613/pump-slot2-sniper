"""Find repeat-name rug bursts among base seed-1 picks (Nov 21-22) and show what each option would do."""
import glob, sys, pandas as pd, numpy as np
R = '/root/aiden-bot/research/rugmem'
X = pd.read_parquet(f'{R}/feats.parquet'); X = X[~X.recreated].set_index('mint').drop(columns='day')
def picks(v, s=1):
    S = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{R}/scores/{v}_s{s}_*.parquet')])
    return S.join(X, on='mint')
B = picks('base'); P = B[B.s >= B.cut].sort_values('ts')
P = P[P.day >= '2026-11-17']
g = P.groupby('k_nm').filter(lambda x: len(x) >= 3 and (x.ret < -0.4).sum() >= 2 and x.ts.max() - x.ts.min() < 3600)
pd.set_option('display.width', 250)
for k, x in g.groupby('k_nm'):
    print('\n##', k)
    x = x.assign(cst=pd.to_datetime(x.ts - 6 * 3600, unit='s').dt.strftime('%m-%d %H:%M:%S'))
    print(x[['cst', 'name', 'symbol', 'ret', 'secs', 's', 'cut', 'crash30', 'nm_n10', 'nm_rug10', 'nm_since_rug', 'sy_since_rug']].round(3).to_string(index=False))
