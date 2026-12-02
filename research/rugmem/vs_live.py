# Does the backtest match the live bot? Compare, for Nov 20-22 (CST days), real live P&L vs backtest baseline.
import json, pandas as pd, numpy as np, time
P = pd.read_parquet('/root/aiden-bot/research/rugmem/picks_all.parquet')
print(P.option.unique())
B = P[(P.option == 'base') & (P.seed == 1)].copy()
print('baseline option used:', B.option.iloc[0], len(B))
recs = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l); recs[t.get('id') or t['mint']] = t
L = pd.DataFrame([dict(mint=t['mint'], ts=t['t0'], net=t['net_sol'], ret=t['ret'], size=t.get('size_sol'))
                  for t in recs.values() if not t.get('dry') and not t.get('probe') and t.get('state') == 'closed' and t.get('net_sol') is not None])
cst = lambda s: pd.to_datetime(s - 6 * 3600, unit='s').dt.strftime('%m-%d')
L['d'] = cst(L.ts); B['d'] = cst(B.ts)
sol = lambda r, s: s * (r + 0.006) - 0.0006
# live "on" hours: from first to last live trade per day, in 1h buckets with >=1 live trade
L['h'] = (L.ts // 3600).astype(int); B['h'] = (B.ts // 3600).astype(int)
onh = set(L.h)
rows = []
for d in ['11-20', '11-21', '11-22']:
    l = L[L.d == d]; b = B[B.d == d]; bon = b[b.h.isin(onh)]
    m = l.merge(b[['mint', 'ret']], on='mint', how='left', suffixes=('', '_bt'))
    matched = m[m.ret_bt.notna()]
    rows.append(dict(day=d, live_trades=len(l), live_net=l.net.sum(), live_avg_size=l['size'].mean(),
                     bt_buys=len(b), bt_net_005=sol(b.ret, 0.05).sum(),
                     bt_buys_live_hours=len(bon), bt_net_live_hours_005=sol(bon.ret, 0.05).sum(),
                     live_coins_in_bt=len(matched),
                     same_coins_live_net=matched.net.sum(), same_coins_bt_at_live_size=sol(matched.ret_bt, matched['size']).sum(),
                     same_coins_live_ret=matched.ret.mean(), same_coins_bt_ret=matched.ret_bt.mean()))
R = pd.DataFrame(rows)
pd.set_option('display.width', 250)
print(R.round(3).to_string())
print('TOTAL', R.drop(columns='day').sum().round(3).to_dict())
