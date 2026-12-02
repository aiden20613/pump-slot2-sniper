# Coins the backtest bought but aiden-live did not (Nov 21-22 CST, when live ran all day): their P&L and live's reason.
import json, collections, pandas as pd
P = pd.read_parquet('/root/aiden-bot/research/rugmem/picks_all.parquet')
B = P[(P.option == 'base') & (P.seed == 1)].copy()
B['d'] = pd.to_datetime(B.ts - 6 * 3600, unit='s').dt.strftime('%m-%d')
B = B[B.d.isin(['11-21', '11-22'])]
live = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe'):
        live[t['mint']] = t
dec = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    try:
        d = json.loads(l)
    except Exception:
        continue
    if d.get('mint'):
        dec[d['mint']] = d
sol = lambda r: 0.05 * (r + 0.006) - 0.0006
only = B[~B.mint.isin([m for m, t in live.items() if t.get('state') == 'closed'])]
why = collections.defaultdict(lambda: [0, 0.0])
for r in only.itertuples():
    t = live.get(r.mint); d = dec.get(r.mint) or {}
    if t is not None:
        k = 'live buy failed on chain' if t.get('state') == 'failed' else f"live state {t.get('state')}"
    elif not d:
        k = 'no live decision (bot off / restarting)'
    else:
        k = str(d.get('why') or d.get('action'))
        k = 'max open positions' if 'open' in k and 'max' in k else 'weather pause' if d.get('paused') else 'score below live cutoff' if not d.get('want') else k[:60]
    why[k][0] += 1; why[k][1] += sol(r.ret)
print('backtest buys Nov 21-22:', len(B), 'at 0.05 SOL:', round(sol(B.ret).sum(), 3))
print('of which live also bought (closed):', len(B) - len(only), round(sol(B[~B.index.isin(only.index)].ret).sum(), 3))
print('backtest-only:', len(only), round(sol(only.ret).sum(), 3))
for k, v in sorted(why.items(), key=lambda kv: -kv[1][1]):
    print(f'  {k:55s} n={v[0]:3d}  {v[1]:+.3f} SOL')
print('sample decision keys:', list(next(iter(dec.values())).keys()))
# live's OWN returns on the shared coins, at a flat 0.05 vs its real sizes
sh = B[~B.index.isin(only.index)]
lr = [(live[m]['ret'], live[m]['net_sol'], live[m].get('size_sol')) for m in sh.mint if m in live]
print('shared coins', len(lr), '| live real net', round(sum(x[1] for x in lr), 3), '| live ret at flat 0.05', round(sum(sol(x[0]) for x in lr), 3),
      '| backtest ret at flat 0.05', round(sol(sh.ret).sum(), 3))
by = collections.defaultdict(lambda: [0, 0.0, 0.0])
for r, n, s in lr:
    by[s][0] += 1; by[s][1] += n; by[s][2] += r
print('by live size:', {k: (v[0], round(v[1], 3), f'{v[2]/v[0]*100:+.1f}%/buy') for k, v in sorted(by.items())})
