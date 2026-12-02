"""For each paper model M (trades + paused = every pick): F1 live (real) coins split by 'M agrees' vs 'F1 only'; and rules
STACK (2nd buy 0.0425 flat on coins both picked, valued with the live trade's real ret), AGREE-ONLY (F1 buys only when M agrees),
and 'agree count' (how many paper models agree with F1). 24 Nov -> now."""
import json, numpy as np, pandas as pd
S = 1795478400
A = pd.concat([pd.DataFrame([json.loads(l) for l in open(f'/root/aiden-bot/data/{f}.jsonl')]) for f in ('trades', 'paused')], ignore_index=True)
A = A[(A.ts >= S) & (A.gap != True)]
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= S: T[t['id']] = t
L = pd.DataFrame([dict(ts=t['opened_at'], mint=t['mint'], sol=t.get('chain_net_sol', t.get('net_sol')) or 0, ret=t['ret']) for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')]).sort_values('ts')
print(f"LIVE F1 alone: {len(L)} buys, net {L.sol.sum():+.2f}, max dip {dd(L.sol.to_numpy()):+.2f}")
print(f"{'model':9s} agree%  agree: per buy rugs  | F1-only: per buy rugs  net  || STACK net / dip      || AGREE-ONLY net / dip  buys")
for m in ['fp', 'copy', 'ens', 'template', 'base', 'shape']:
    mm = set(A[A.model == m].mint); b = L.mint.isin(mm); Lb, Lo = L[b], L[~b]
    s2 = 0.0425 * (Lb.ret.to_numpy() + 0.006) - 0.0006
    st = pd.concat([L[['ts', 'sol']], pd.DataFrame({'ts': Lb.ts.to_numpy(), 'sol': s2})]).sort_values('ts')
    print(f"{m:9s} {b.mean()*100:4.0f}%   {Lb.ret.mean()*100:+5.1f}% {(Lb.ret<-.4).mean()*100:3.0f}%     | {Lo.ret.mean()*100:+5.1f}% {(Lo.ret<-.4).mean()*100:3.0f}% {Lo.sol.sum():+5.2f} || {st.sol.sum():+.2f} / {dd(st.sol.to_numpy()):+.2f}   || {Lb.sol.sum():+.2f} / {dd(Lb.sol.to_numpy()):+.2f}  {len(Lb)}")
M = ['fp', 'copy', 'ens', 'template', 'base', 'shape']
k = L.mint.map(lambda x: 0).astype(int)
for m in M: k += L.mint.isin(set(A[A.model == m].mint)).astype(int)
print('\nhow many of the 6 paper models also picked the F1 coin:')
for n in range(7):
    g = L[k == n]
    if len(g): print(f"  {n}: {len(g):4d} buys  per buy {g.ret.mean()*100:+5.1f}%  rugs {(g.ret<-.4).mean()*100:3.0f}%  net {g.sol.sum():+.2f}")
for n in (1, 2, 3):
    g = L[k >= n]; print(f"F1 only when >= {n} models agree: net {g.sol.sum():+.2f}  max dip {dd(g.sol.to_numpy()):+.2f}  buys {len(g)}")
