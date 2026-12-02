"""Inputs for the non-SOL exit study (copy of research/nonsol-live/build_fast.py, extended to 11-29, memory-lean:
the FAST inputs are computed on a slim frame first, the 81 fp inputs are joined afterwards; same columns, same order).
  table.parquet : the --scope all launch table (launches/*.parquet, all rows in output order) + the 16 FAST inputs
                  computed over ALL launches (SOL + non-SOL, one shared name/symbol memory, like the engine history)
                  + quote info: nonsol, qgroup, established (quote mint had >= 1000 non-SOL launches before that day).
fold / fast_inputs are imported read-only from learner/f1_daily.py. (sol_fast.parquet is not rebuilt: variant A not used.)
"""
import gc, glob, json, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/learner')
from f1_daily import fold, fast_inputs, FAST
R = '/root/aiden-bot/research/nonsol-exits'
t0 = time.time()
def log(m): print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
EXTRA = ['mint', 'ts', 'slot', 'name', 'symbol', 'creator', 'ret', 'why', 'secs', 'gap', 'crash', 'hole', 'n_trades', 'crash30',
         'quote_mint', 'init_vqr', 'exit_vtr', 'entry_fee_bps', 'day']
files = sorted(glob.glob(f'{R}/launches/*.parquet'))
D = pd.concat([pd.read_parquet(f, columns=EXTRA) for f in files], ignore_index=True)
D['recreated'] = D.mint.duplicated(keep='first')
D['k_nm'] = D.name.map(fold); D['k_sy'] = D.symbol.map(fold)
log(f'all-scope rows {len(D)}, non-SOL {D.quote_mint.notna().sum()}; building FAST over all launches')
F = fast_inputs(D[['ts', 'secs', 'ret', 'gap', 'k_nm', 'k_sy']])
gc.collect()
log('fast inputs (shared memory) done')
X = pd.concat([pd.read_parquet(f, columns=FP) for f in files], ignore_index=True)
assert len(X) == len(D)
D = pd.concat([D[EXTRA], X, D[['recreated', 'k_nm', 'k_sy']], F], axis=1)
del X, F; gc.collect()
D['nonsol'] = D.quote_mint.notna()
Q = {'TTWofwAge91oFhZs7kpQdyrVRkmevgM88xijGvQFbKo': 'TTWO', 'SPCXxcqXj6e5dJDVNovHN8744zkbhM2bYudU45BimGb': 'SPCX',
     'pumpCmXqMfrsAkQ5r49WcJnRayYRqmXz6ae8H7H9Dfn': 'PUMP', 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v': 'USDC'}
def qg(q):
    if q is None or (isinstance(q, float) and np.isnan(q)): return 'SOL'
    if q in Q: return Q[q]
    if q.startswith('Xs'): return 'xStocks'
    if q.endswith('pump') or q.endswith('bonk'): return 'memecoin-quote'
    return 'other'
D['qgroup'] = D.quote_mint.map(qg)
N = D[D.nonsol & ~D.recreated]
cnt = N.groupby(['quote_mint', 'day']).size().rename('n').reset_index().sort_values(['quote_mint', 'day'])
cnt['before'] = cnt.groupby('quote_mint').n.cumsum() - cnt.n
D = D.merge(cnt[['quote_mint', 'day', 'before']], on=['quote_mint', 'day'], how='left')
D['established'] = D.nonsol & (D.before.fillna(0) >= 1000)
D['curve_end'] = D.exit_vtr <= 2.7990e14 + 1e9
D.to_parquet(f'{R}/table.parquet')
log(f'wrote table.parquet {D.shape}')
x = D[D.nonsol & ~D.recreated]
log('non-SOL per qgroup (rows, established rows):\n' + x.groupby('qgroup').agg(n=('mint', 'size'), est=('established', 'sum'),
    ret=('ret', 'mean'), crash=('crash', 'mean')).to_string())
