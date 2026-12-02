"""Combine relay trades for window launches, pick the RPC sample (all rugs + busy non-rug controls).
-> trades.parquet (all window launches, ets-t0 <= 150), sample.parquet"""
import glob, pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/rugstudy'
C = pd.read_parquet(f'{S}/coins.parquet')
T = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/rx/tr_*.parquet'))])
T = T[T.mint.isin(set(C.mint))].drop_duplicates(['sig', 'ei'])
t0 = C.set_index('mint').ts
T['t'] = T.ets - T.mint.map(t0)
T = T.sort_values(['mint', 'slot', 'recv_us', 'ei']).reset_index(drop=True)
T.to_parquet(f'{S}/trades.parquet')
print('trades', len(T), 'mints', T.mint.nunique(), 'of', len(C))
rng = np.random.default_rng(7)
rug = C[C.rug]
ctl_pool = C[(~C.rug) & C.top10 & (C.gap == 0)]
top2 = ctl_pool[ctl_pool.top2]
rest = ctl_pool[~ctl_pool.top2]
ctl = pd.concat([top2, rest.sample(n=min(len(rest), 900 - len(top2)), random_state=7)])
# small random sample of quiet non-rugs (for the quiet rugs' comparison)
quiet = C[(~C.rug) & (~C.top10) & (C.gap == 0)].sample(n=200, random_state=7)
Sm = pd.concat([rug.assign(grp='rug'), ctl.assign(grp='ctl_busy'), quiet.assign(grp='ctl_quiet')])
Sm = Sm.drop_duplicates('mint')
# priority: live-bought first, then top2, then top10, then rest; interleave rug/ctl
Sm['prio'] = np.select([Sm.live_n.fillna(0) > 0, Sm.top2, Sm.top10], [0, 1, 2], 3)
Sm['r'] = rng.random(len(Sm))
Sm = Sm.sort_values(['prio', 'r']).reset_index(drop=True)
Sm.to_parquet(f'{S}/sample.parquet')
print(Sm.groupby(['grp', 'prio']).size())
print('gap share of rugs', (rug.gap != 0).mean())
