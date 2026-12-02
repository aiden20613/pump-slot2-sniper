"""Graduation rate by quote group: launches 11-10..11-18, graduations seen through 11-20."""
import glob, pandas as pd, numpy as np
G = pd.concat([pd.read_parquet(p) for p in glob.glob('/root/aiden-bot/research/bundles/out/grad-2026-*.parquet')]).drop_duplicates('mint')
A = pd.read_parquet('/root/.hermes/cache/scratch/pf/all_creates.parquet', columns=['mint', 'ts', 'quote_mint', 'mayhem', 'day'])
A = A[(A.day >= '2026-11-10') & (A.day <= '2026-11-18')].copy()
SOLQ = {'11111111111111111111111111111111', 'So11111111111111111111111111111111111111112'}
NAMES = {'TTWofwAge91oFhZs7kpQdyrVRkmevgM88xijGvQFbKo': 'TTWO', 'pumpCmXqMfrsAkQ5r49WcJnRayYRqmXz6ae8H7H9Dfn': 'PUMP',
         'SPCXxcqXj6e5dJDVNovHN8744zkbhM2bYudU45BimGb': 'SPCX', 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v': 'USDC'}
qm = A.quote_mint.fillna('11111111111111111111111111111111')
def grp(m, may):
    if m in SOLQ: return 'Mayhem SOL' if may else 'SOL'
    if may: return 'Mayhem non-SOL'
    if m in NAMES: return NAMES[m]
    if m.startswith('Xs'): return 'xStocks'
    if m.endswith('pump') or m.endswith('bonk'): return 'memecoin-quote'
    return 'other'
A['g'] = [grp(m, bool(y)) for m, y in zip(qm, A.mayhem)]
A['ns'] = np.select([A.g == 'SOL', A.g.str.startswith('Mayhem')], ['SOL', 'Mayhem'], 'non-SOL')
A = A.merge(G, on='mint', how='left')
A['grad'] = A.grad_ts.notna(); A['mins'] = (A.grad_ts - A.ts) / 60
def s(x):
    g = x[x.grad]
    return pd.Series({'launches/day': len(x) / 9, 'grads/day': g.shape[0] / 9, 'rate %': x.grad.mean() * 100,
                      'per 1000': x.grad.mean() * 1000, 'med mins': g.mins.median(), '<=2 min % of grads': (g.mins <= 2).mean() * 100,
                      '<=10 min %': (g.mins <= 10).mean() * 100})
pd.set_option('display.width', 250)
print(A.groupby('ns').apply(s).round(2).to_string())
print(A.groupby('g').apply(s).round(2).to_string())
print(A.groupby(['day', 'ns']).grad.mean().mul(100).unstack().round(2).to_string())
print('unmatched graduations (launched before 11-10 or after 11-18):', (~G.mint.isin(A.mint)).sum())
