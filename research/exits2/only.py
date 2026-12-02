"""A-only vs BASE-only TEST picks (same seed): count, +100% hit share, rug share, mean ret under the A exit."""
import glob, pandas as pd
O = '/root/aiden-bot/research/exits2'; S = '/root/.hermes/cache/scratch/exits2'
P = pd.read_parquet(f'{O}/picks.parquet'); P = P[P.day >= '2026-11-17']
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint']).merge(pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/sim/*.parquet')]), on='mid').set_index('mint')
for s in (1, 2, 3, 4):
    a = set(P[(P.rule == 'A') & (P.seed == s)].mint); b = set(P[(P.rule == 'BASE') & (P.seed == s)].mint)
    for lab, m in (('A-only', a - b), ('BASE-only', b - a), ('both', a & b)):
        J = T.reindex(list(m))
        print(f'seed {s} {lab:9s} n {len(m):5d}  hit+100 {(J.why_A == 0).mean()*100:5.1f}%  rug(A exit) {(J.ret_A < -0.4).mean()*100:5.1f}%  '
              f'mean ret A-exit {J.ret_A.mean()*100:+6.2f}%  now-exit {J.ret_BASE.mean()*100:+6.2f}%')
