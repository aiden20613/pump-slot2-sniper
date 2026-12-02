"""Union rules on paper picks (24 Nov -> now): buy a coin ONCE if any of copy/fp/ens picked it (and variants), 0.0425 flat."""
import json, numpy as np, pandas as pd
S = 1795478400
P = pd.DataFrame([json.loads(l) for l in open('/root/aiden-bot/data/trades.jsonl')])
P = P[(P.ts >= S) & (P.gap != True)].sort_values('ts')
P['day'] = pd.to_datetime(P.ts, unit='s').dt.strftime('%m-%d')
s = 0.0425
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= S: T[t['id']] = t
L = pd.DataFrame([dict(ts=t['opened_at'], mint=t['mint'], sol=t.get('chain_net_sol', t.get('net_sol')) or 0, ret=t['ret']) for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')]).sort_values('ts')
L['day'] = pd.to_datetime(L.ts, unit='s').dt.strftime('%m-%d')
nd = P.day.nunique()
def show(lab, g):
    g = g.sort_values('ts'); sol = s * (g.ret + 0.006) - 0.0006
    print(f"{lab:34s} {len(g)/nd:5.0f}/day  {g.ret.mean()*100:+5.1f}%/buy  rugs {(g.ret<-.4).mean()*100:3.0f}%  net {sol.sum():+6.2f}  max dip {dd(sol.to_numpy()):+5.2f}  per|dip| {sol.sum()/nd/abs(dd(sol.to_numpy())):.2f}")
    return g.assign(sol=sol)
three = P[P.model.isin(['copy', 'fp', 'ens'])]
k = three.groupby('mint').model.nunique()
first = three.drop_duplicates('mint')
show('fp alone', P[P.model == 'fp'])
u = show('ANY of copy/fp/ens, buy once', first)
show('2+ of copy/fp/ens agree, buy once', first[first.mint.isin(k[k >= 2].index)])
show('all 3 agree, buy once', first[first.mint.isin(k[k >= 3].index)])
lv = L.assign(sol=L.sol)
print(f"{'LIVE F1 (real)':34s} {len(L)/nd:5.0f}/day  {L.ret.mean()*100:+5.1f}%/buy  rugs {(L.ret<-.4).mean()*100:3.0f}%  net {L.sol.sum():+6.2f}  max dip {dd(L.sol.to_numpy()):+5.2f}  per|dip| {L.sol.sum()/nd/abs(dd(L.sol.to_numpy())):.2f}")
ex = u[~u.mint.isin(L.mint)]
comb = pd.concat([L[['ts', 'mint', 'sol', 'ret', 'day']], ex[['ts', 'mint', 'sol', 'ret', 'day']]]).sort_values('ts')
print(f"{'LIVE F1 + coins only copy/fp/ens had':34s} {len(comb)/nd:5.0f}/day  {comb.ret.mean()*100:+5.1f}%/buy  rugs {(comb.ret<-.4).mean()*100:3.0f}%  net {comb.sol.sum():+6.2f}  max dip {dd(comb.sol.to_numpy()):+5.2f}  per|dip| {comb.sol.sum()/nd/abs(dd(comb.sol.to_numpy())):.2f}")
print(f"overlap: of the ANY-union coins, {u.mint.isin(L.mint).mean()*100:.0f}% were also live F1 buys")
D = pd.DataFrame({'ANY once': u.groupby('day').sol.sum(), 'LIVE F1': L.groupby('day').sol.sum(), 'F1 + extra': comb.groupby('day').sol.sum()}).fillna(0)
print(D.round(2).to_string())
