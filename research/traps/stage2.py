"""Step 2: prevalence of trap early buyers per day (all SOL launches + V1F picks) and V1F pick P&L with vs without.
env SEEDS (default 1,2,3,4). -> prev_daily.csv, prev_period.csv, printed tables"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/traps')
from common import *
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1,2,3,4').split(',')]
DEFS = os.environ.get('DEFS', 'T10_40,T5_30,T20_50,FS,FSL').split(',')
M = outcomes()
P = pd.read_parquet(f'{C}/pit.parquet', columns=['mint', 'wallet', 'early_sol', 'n_past', 'm_ret', 'lose_sh', 'same_n24'])
P = P[P.mint.isin(M.index)]
FL = trap_flags(P)
days = sorted(d for d in M.day.unique() if '2026-10-30' <= d <= '2026-12-04')
U = M[M.day.isin(days)].copy()
for k in DEFS: U[k] = U.index.isin(FL[k])
rows = []
for d, g in U.groupby('day'):
    r = dict(day=d, launches=len(g)); r.update({f'all_{k}': 100 * g[k].mean() for k in DEFS}); rows.append(r)
A = pd.DataFrame(rows).set_index('day')
# V1F picks (live rule sim) per seed
legs = []
for s in SEEDS:
    S = scores('V1F', s, days)
    if S is None: continue
    Y = sim(picks(S, M)); Y['seed'] = s
    for k in DEFS: Y[k] = Y.mint.isin(FL[k])
    legs.append(Y)
L = pd.concat(legs, ignore_index=True); L['per'] = L.day.map(per_of)
L.to_parquet(f'{R}/legs_base.parquet')
pk = L.groupby(['day', 'seed'])[DEFS].mean().groupby('day').mean() * 100
A = A.join(pk.add_prefix('pick_')); A['picks'] = L.groupby('day').size() / L.groupby('day').seed.nunique()
A.round(2).to_csv(f'{R}/prev_daily.csv')
pd.set_option('display.width', 250)
print('PER DAY: % of all SOL launches / % of V1F picks (mean of seeds) with >= 1 trap early buyer')
print(A[['launches'] + [f'all_{k}' for k in DEFS] + ['picks'] + [f'pick_{k}' for k in DEFS]].round(1).to_string())
out = []
for k in DEFS:
    for (per, s), g in L.groupby(['per', 'seed']):
        for flag, h in g.groupby(g[k]):
            out.append(dict(defn=k, per=per, seed=s, trap=flag, buys=len(h), sol=h.sol.sum(), pct=100 * h.sol.sum() / h['size'].sum(),
                            rug=100 * h.rug.mean(), avg_ret=100 * h.ret.mean()))
Q = pd.DataFrame(out); Q.to_csv(f'{R}/prev_period.csv', index=False)
T = Q.groupby(['defn', 'per', 'trap']).agg(buys=('buys', 'mean'), sol=('sol', 'mean'), pct=('pct', 'mean'), rug=('rug', 'mean'), ret=('avg_ret', 'mean'))
print('\nV1F picks WITH (True) vs WITHOUT (False) trap early buyer, per period (mean of seeds; sol = total SOL in period)')
print(T.round(2).to_string())
