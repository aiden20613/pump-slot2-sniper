"""Gate: sim3 t30s20h120 (= live +30/-20/120 s) vs stored launch-table ret, all launches and F1 picks, per period."""
import glob, numpy as np, pandas as pd
S = '/root/aiden-bot/research/exits3/cache'
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint', 'day', 'ret', 'gap', 'secs'])
R = pd.concat([pd.read_parquet(f, columns=['mid', 'ret_t30s20h120', 'secs_t30s20h120']) for f in sorted(glob.glob(f'{S}/sim/*.parquet'))])
C = pd.read_parquet(f'{S}/cover.parquet')
t = T.merge(R, on='mid', how='left').merge(C, on='mid')
t = t[t.ret.notna() & ~t.gap.fillna(False)]
has = t.ret_t30s20h120.notna(); d = (t.ret_t30s20h120 - t.ret).abs()
def rep(m, lab):
    h = m & has
    print(f'{lab:28s} n {m.sum():7d} has_path {h.sum()/m.sum()*100:6.2f}%  exact(<1e-9) {(d[h] < 1e-9).mean()*100:6.2f}%  <0.1pt {(d[h] < 1e-3).mean()*100:6.2f}%  >5pt {(d[h] > 0.05).mean()*100:5.2f}%')
rep(t.day >= '2026-10-09', 'all launches')
rep(t.day >= '2026-11-03', 'all from 3 Nov')
rep((t.day >= '2026-11-03') & t.covered, 'all from 3 Nov, covered')
rep((t.day >= '2026-11-26'), 'all 26-29 Nov')
P = pd.concat([pd.read_parquet(f) for f in glob.glob('/root/aiden-bot/research/rugwave/scores/F1_s*_*.parquet')] +
              [pd.read_parquet(f) for f in glob.glob(f'{S}/scores/STORED_s*_2026-11-2[6-9].parquet')])
pm = P[P.s >= P.cut].mint.unique()
ip = t.mint.isin(pm)
rep(ip, 'F1 picks (4 seeds), 30 Oct-29 Nov')
rep(ip & (t.day >= '2026-11-26'), 'F1 picks 26-29 Nov')
rep(ip & t.covered, 'F1 picks, covered hours')
x = t[ip & has]
print('picks mean ret stored %+.4f sim %+.4f' % (x.ret.mean(), x.ret_t30s20h120.mean()))
