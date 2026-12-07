"""Backtest of the live rule limited to launches linked by the STREAM-ONLY index (extra.py: ls2 = creator or slot 0-1 buyer
shares a pump tx / create tx with a wallet that shared a pump tx with a known whale; no RPC). Compare with RPC variant b.
run after pit_bt.py + extra.py. out: pit/bt_stream.csv"""
import json, collections
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/walletlink/pit'; OUT = '/root/aiden-bot/research/walletlink/pit'
T = pd.read_parquet(f'{S}/linked_pit.parquet').merge(pd.read_parquet(f'{S}/stream_linked.parquet'), on='mint').sort_values('ts', kind='stable').reset_index(drop=True)
W = pd.read_parquet(f'{S}/launch_pit.parquet')[['mint', 'w_ets']]; T = T.merge(W, on='mint')
H = pd.read_parquet(f'{S}/launch_pit.parquet')[['mint', 'secs']]; T = T.merge(H, on='mint')
ts = T.ts.values; keys = T.dev4.values; wets = T.w_ets.values; ret = T.ret.values; hold = T.secs.fillna(120).values; day = T.day.values
idx = collections.defaultdict(list); base = []
for i in range(len(T)):
    k = keys[i]
    if k != k or k == 0: continue
    prev = [j for j in idx[k] if ts[j] >= ts[i] - 3600]
    if prev and any(wets[j] == wets[j] and wets[j] <= ts[i] for j in prev): base.append(i)
    idx[k].append(i)
def run(sel):
    o = []; op = []
    for i in sorted(sel):
        if ret[i] != ret[i]: continue
        op = [x for x in op if x > ts[i]]
        if len(op) >= 5: continue
        op.append(ts[i] + hold[i]); o.append(i)
    o = np.array(o, int); return o, 0.03 * (ret[o] + 0.006) - 0.0006
R = []
for lab, sel in (('a live rule', base), ('b linked (RPC index)', [i for i in base if T.linked[i]]),
                 ('b-stream linked (stream-only index, 2 hops)', [i for i in base if T.ls2[i]]),
                 ('b-stream 1 hop (whale itself or co-user)', [i for i in base if T.ls1[i]])):
    o, p = run(sel)
    for per, m in (('30 Nov-4 Dec', day[o] < '2026-12-05'), ('5-6 Dec (OOS)', day[o] >= '2026-12-05')):
        q = p[m]; c = np.cumsum(q); dd = float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c)) if len(q) else 0
        R.append(dict(variant=lab, period=per, buys=len(q), pnl=round(float(q.sum()), 3), drop=round(dd, 3), ratio=round(float(q.sum()) / dd, 2) if dd else None))
R = pd.DataFrame(R); print(R.to_string(index=False)); R.to_csv(f'{OUT}/bt_stream.csv', index=False)
