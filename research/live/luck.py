"""Is the recent live loss within normal variation? Live per-day per-buy vs the walk-forward F1 replay distribution."""
import json, numpy as np, pandas as pd
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= 1795751160 - 86400 * 3: T[t['id']] = t   # from 24 Nov 03:46
X = pd.DataFrame([t for t in T.values() if t['state'] in ('closed', 'failed', 'stranded') and t['opened_at'] >= 1795491960])
X['day'] = pd.to_datetime(X.opened_at, unit='s').dt.strftime('%m-%d')
sd = X.ret.std()
print(f'live F1 since 24 Nov 03:46: {len(X)} trades, per buy {X.ret.mean()*100:+.2f}% (sd per trade {sd*100:.0f}%), rugs {(X.ret<-.4).mean()*100:.1f}%')
for d, g in X.groupby('day'):
    se = g.ret.std() / np.sqrt(len(g))
    print(f'  {d}: {len(g):4d} trades  per buy {g.ret.mean()*100:+5.2f}% ± {1.96*se*100:4.1f}  rugs {(g.ret<-.4).mean()*100:4.1f}%  TP {(g.ret>0.25).mean()*100:4.1f}%  net {g.net_sol.sum():+.3f}')
# replay distribution (4 seeds, stored ret) per day and per 400-trade block
S = '/root/.hermes/cache/scratch/exits2'; RW = '/root/aiden-bot/research/rugwave'
R = pd.read_parquet(f'{S}/targets.parquet', columns=['mint', 'ret']).drop_duplicates('mint').set_index('mint').ret
rows = []; blocks = []
for s in (1, 2, 3, 4):
    P = pd.concat([pd.read_parquet(f'{RW}/scores/F1_s{s}_{d}.parquet') for d in pd.date_range('2026-10-30', '2026-11-25').strftime('%Y-%m-%d')])
    P = P[P.s >= P.cut].copy(); P['ret'] = R.reindex(P.mint).to_numpy(); P = P[P.ret.notna()]
    for d, g in P.groupby('day'): rows.append(dict(seed=s, day=d, n=len(g), pb=g.ret.mean(), rug=(g.ret < -.4).mean()))
    v = P.ret.to_numpy()
    for i in range(0, len(v) - 400, 200): blocks.append(v[i:i + 400].mean())
D = pd.DataFrame(rows); B = np.array(blocks)
print(f'\nreplay 30 Oct-25 Nov (4 seeds): per buy {D.pb.mean()*100:+.2f}% avg; days with per buy < 0: {(D.pb<0).sum()} of {len(D)} seed-days ({(D.pb<0).mean()*100:.0f}%)')
print(f'replay worst seed-days per buy: {sorted((D.pb*100).round(1).tolist())[:6]}')
print(f'replay 400-trade blocks: mean {B.mean()*100:+.2f}%, 5th pct {np.percentile(B,5)*100:+.2f}%, 1st pct {np.percentile(B,1)*100:+.2f}%, min {B.min()*100:+.2f}%, share < 0: {(B<0).mean()*100:.1f}%')
wk = D.assign(w=pd.to_datetime(D.day).dt.strftime('%U')).groupby('w').agg(first=('day', 'min'), pb=('pb', 'mean'), rug=('rug', 'mean'))
print('replay per week:'); print((wk.assign(pb=wk.pb*100, rug=wk.rug*100)).round(2).to_string())
last = X.sort_values("opened_at").tail(418)
print(f'\nlive last 418 trades (27 Nov 00:00 -> now): per buy {last.ret.mean()*100:+.2f}%, rugs {(last.ret<-.4).mean()*100:.1f}%  -> percentile among replay 400-blocks: {(B < last.ret.mean()).mean()*100:.1f}%')
