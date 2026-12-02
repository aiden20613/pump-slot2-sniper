"""What retraining changed: pick overlap vs BASE, runner rate (+100% hits) and rug share of picks, and one example coin
that retrained +100/-60/2m (A) buys and the current model (BASE) doesn't. -> research/exits2/changes.txt"""
import glob, numpy as np, pandas as pd
O = '/root/aiden-bot/research/exits2'; S = '/root/.hermes/cache/scratch/exits2'; RW = '/root/aiden-bot/research/rugwave'
P = pd.read_parquet(f'{O}/picks.parquet')
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint']).merge(
    pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/sim/*.parquet')]), on='mid').set_index('mint')
out = []
for per, (a, b) in (('TUNE', ('2026-10-30', '2026-11-16')), ('TEST', ('2026-11-17', '2026-11-25'))):
    Q = P[(P.day >= a) & (P.day <= b)]
    out.append(f'{per}: per rule (seed-pooled picks): share also picked by BASE same seed | +100% hit under A exit | rug<-40% under own exit | %/buy own exit | %/buy under +30/-20/2m')
    for r in sorted(Q.rule.unique()):
        x = Q[Q.rule == r]; ov = []
        for s in x.seed.unique():
            bm = set(Q[(Q.rule == 'BASE') & (Q.seed == s)].mint); ov.append(x[x.seed == s].mint.isin(bm).mean())
        J = T.reindex(x.mint)
        hitA = (J.why_A == 0).mean()
        out.append(f'  {r:5s} n/seed {len(x)/x.seed.nunique():6.0f}  overlap {np.mean(ov)*100:5.1f}%  hit+100 {hitA*100:5.1f}%  rug {(x.ret < -0.4).mean()*100:5.1f}%  '
                   f'own {x.ret.mean()*100:+5.2f}%  now-exit {x.ret_now.mean()*100:+5.2f}%')
# example: A pick in TEST (both seeds) not picked by BASE (either seed), A exit hit +100%
Q = P[(P.day >= '2026-11-17')]
a = Q[Q.rule == 'A']; bm = set(Q[Q.rule == 'BASE'].mint)
cnt = a.groupby('mint').seed.nunique(); both = set(cnt[cnt == a.seed.nunique()].index)
c = a[a.mint.isin(both) & ~a.mint.isin(bm) & (a.why == 0)].copy(); c['m'] = c.s - c.cut
c = c.sort_values('m', ascending=False).drop_duplicates('mint')
out.append(f'A-only TEST coins (both seeds, no BASE seed): {a[a.mint.isin(both) & ~a.mint.isin(bm)].mint.nunique()}, of them +100% hits: {len(c)}')
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'name', 'symbol', 'dev_sol', 's_buy_sol', 's_sell_sol', 'n_buyers01', 'max_buy', 'cr_prev', 'ret', 'secs', 'why'])
               for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-11-*.parquet'))]).drop_duplicates('mint').set_index('mint')
for mint in c.mint.head(3):
    e = c[c.mint == mint].iloc[0]; l = L.loc[mint]; j = T.loc[mint]
    bs = pd.read_parquet(f'{RW}/scores/F1_s1_{e.day}.parquet').set_index('mint').loc[mint]
    out.append(f"EXAMPLE {l['name']} ({l.symbol}) {mint} {pd.to_datetime(l.ts, unit='s')} UTC: A score {e.s:.4f} vs cut {e.cut:.4f} (BUY); "
               f"BASE seed1 score {bs.s:.4f} vs cut {bs.cut:.4f} (SKIP). Under A exit: ret {j.ret_A*100:+.1f}% after {j.secs_A:.0f}s; "
               f"under +30/-20/2m: {j.ret_BASE*100:+.1f}% ({l.why}, {l.secs:.0f}s); +100/-60/5m {j.ret_B*100:+.1f}%. Inputs: dev {l.dev_sol:.2f} SOL, "
               f"slot0-1 buys {l.s_buy_sol:.2f} SOL / sells {l.s_sell_sol:.2f}, buyers {l.n_buyers01}, max buy {l.max_buy:.2f}, creator prev launches {l.cr_prev}")
txt = '\n'.join(out); print(txt); open(f'{O}/changes.txt', 'w').write(txt + '\n')
