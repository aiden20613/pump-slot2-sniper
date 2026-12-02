"""F1 live (real, already tier-sized) + fp-only extra coins, fp sized by score tiers (0.0425 x [0.5,1,1,1,2]; edges = quintiles of
fp's score margin on paper picks 18-23 Nov, i.e. before the test window). 24 Nov -> now."""
import json, numpy as np, pandas as pd
S = 1795478400
A = pd.DataFrame([json.loads(l) for l in open('/root/aiden-bot/data/trades.jsonl')])
A = A[(A.model == 'fp') & (A.gap != True)].sort_values('ts')
A['m'] = A.score - A.cutoff
E = np.quantile(A[A.ts < S].m, [.2, .4, .6, .8]); MULT = np.array([.5, 1, 1, 1, 2])
P = A[A.ts >= S].copy(); P['day'] = pd.to_datetime(P.ts, unit='s').dt.strftime('%m-%d')
P['flat'] = 0.0425 * (P.ret + 0.006) - 0.0006
P['tier'] = 0.0425 * MULT[np.searchsorted(E, P.m.to_numpy(), 'left')] * (P.ret + 0.006) - 0.0006
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= S: T[t['id']] = t
L = pd.DataFrame([dict(ts=t['opened_at'], mint=t['mint'], sol=t.get('chain_net_sol', t.get('net_sol')) or 0) for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')]).sort_values('ts')
L['day'] = pd.to_datetime(L.ts, unit='s').dt.strftime('%m-%d')
X = P[~P.mint.isin(L.mint)]
print('fp tier edges (score margin, 18-23 Nov quintiles):', np.round(E, 4).tolist())
for lab, col in (('flat 0.0425', 'flat'), ('dynamic tiers', 'tier')):
    c = pd.concat([L[['ts', 'sol', 'day']], X[['ts', col, 'day']].rename(columns={col: 'sol'})]).sort_values('ts')
    print(f"F1 + fp extras ({lab:13s}): net {c.sol.sum():+.2f}  max dip {dd(c.sol.to_numpy()):+.2f}   | fp extras alone {X[col].sum():+.2f} ({len(X)} coins)  | fp alone all coins {P[col].sum():+.2f} dip {dd(P[col].to_numpy()):+.2f}")
    if col == 'tier': D = c.groupby('day').sol.sum()
print(f"LIVE F1 alone             : net {L.sol.sum():+.2f}  max dip {dd(L.sol.to_numpy()):+.2f}")
print(pd.DataFrame({'F1 alone': L.groupby('day').sol.sum(), 'F1+fp tiers': D}).round(2).to_string())
