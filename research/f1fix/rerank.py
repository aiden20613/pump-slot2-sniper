"""How each variant ranks TODAY's (2 Dec) REAL live buys: real legs from data-live/trades.jsonl (dry/probe excluded, last row per id),
live score/cut/tier from data-live/decisions.jsonl. For each variant/seed: does the coin still pass the cutoff, and is it still 2x tier?
Rug = live leg ret < -0.4.   env SEEDS VARS TAG -> rerank_<TAG>.txt, rerank_<TAG>.csv
"""
import json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/f1fix')
R = '/root/aiden-bot/research/f1fix'
import importlib.util
spec = importlib.util.spec_from_file_location('fe', f'{R}/eval.py'); fe = importlib.util.module_from_spec(spec)
sys.argv = ['x']; os.environ.setdefault('PERS', 'D2'); spec.loader.exec_module(fe)
S0 = int(pd.Timestamp('2026-12-02', tz='UTC').timestamp())
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe'): T[t['id']] = t
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if (d.get('at') or 0) >= S0 and d.get('score') is not None: D[d['mint']] = d
rows = []
for t in T.values():
    if t.get('opened_at', 0) < S0 or t.get('state') != 'closed' or t.get('ret') is None: continue
    rows.append(dict(mint=t['mint'], name=t.get('name'), at=t['opened_at'], ret=t['ret'], leg=(t.get('stack') or {}).get('leg', 1)))
X = pd.DataFrame(rows)
c = X.groupby('mint').agg(name=('name', 'first'), at=('at', 'min'), ret=('ret', 'min'), legs=('leg', 'size')).reset_index()
c['rug'] = c.ret < -0.4
c['live_m'] = c.mint.map(lambda m: D.get(m, {}).get('score', np.nan) - D.get(m, {}).get('cut', np.nan))
c['live_2x'] = c.live_m > fe.LIVE[-1]
out = [f'2 Dec REAL live coins (closed, 00:00 -> {pd.Timestamp(c["at"].max(), unit="s"):%H:%M} UTC): {len(c)} coins, {int(c.rug.sum())} rugged; '
       f'2x tier: {int(c.live_2x.sum())} coins, {int(c[c.live_2x].rug.sum())} rugged']
out.append('variant seed | real rug coins scored | still bought | of them 2x tier | real non-rug coins: still bought, 2x')
for seed in fe.SEEDS:
    for v in fe.VARS:
        try: F = fe.scores(v, seed)
        except FileNotFoundError: continue
        f = F.reindex(c.mint); m = (f.s - f.cut).to_numpy()
        c[f'{v}_s{seed}'] = m
        sc = ~np.isnan(m); buy = m >= 0; top = m > fe.LIVE[-1]; r = c.rug.to_numpy()
        out.append(f'{v:5s} s{seed} | {int((r & sc).sum()):3d} | {int((r & buy).sum()):3d} | {int((r & top).sum()):3d} | '
                   f'{int((~r & buy).sum())}/{int((~r & sc).sum())}, {int((~r & top).sum())}')
c.to_csv(f'{R}/rerank_{fe.TAG}.csv', index=False)
open(f'{R}/rerank_{fe.TAG}.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
