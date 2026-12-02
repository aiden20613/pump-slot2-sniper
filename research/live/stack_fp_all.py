"""Stacking: F1 live (real) + fp buys EVERY coin it picks (a 2nd buy when F1 also bought it). 2nd buy on overlap coins is
valued with the LIVE trade's real ret (same coin, same exit), extras with paper ret. fp sized flat 0.0425 or by its tiers."""
import json, numpy as np, pandas as pd
S = 1795478400
A = pd.concat([pd.DataFrame([json.loads(l) for l in open('/root/aiden-bot/data/trades.jsonl')]), pd.DataFrame([json.loads(l) for l in open('/root/aiden-bot/data/paused.jsonl')])], ignore_index=True)
A = A[(A.model == 'fp') & (A.gap != True)].sort_values('ts'); A['m'] = A.score - A.cutoff
E = np.quantile(A[A.ts < S].m, [.2, .4, .6, .8]); MULT = np.array([.5, 1, 1, 1, 2])
P = A[A.ts >= S].copy()
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= S: T[t['id']] = t
L = pd.DataFrame([dict(ts=t['opened_at'], mint=t['mint'], sol=t.get('chain_net_sol', t.get('net_sol')) or 0, ret=t['ret'], size=t['size_sol']) for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')]).sort_values('ts')
lr = L.drop_duplicates('mint').set_index('mint').ret
P['both'] = P.mint.isin(lr.index); P['r'] = np.where(P.both, P.mint.map(lr), P.ret)
P['day'] = pd.to_datetime(P.ts, unit='s').dt.strftime('%m-%d'); L['day'] = pd.to_datetime(L.ts, unit='s').dt.strftime('%m-%d')
print(f'F1 live buys {len(L)}, fp picks {len(P)}, both {P.both.sum()} ({P.both.mean()*100:.0f}% of fp); live per buy on BOTH coins {P[P.both].r.mean()*100:+.1f}% vs F1-only coins {L[~L.mint.isin(P.mint)].ret.mean()*100:+.1f}%, rugs both {(P[P.both].r<-.4).mean()*100:.0f}% vs F1-only {(L[~L.mint.isin(P.mint)].ret<-.4).mean()*100:.0f}%')
print(f"LIVE F1 alone                      net {L.sol.sum():+.2f}  max dip {dd(L.sol.to_numpy()):+.2f}  SOL at work {L['size'].sum():.1f}")
for lab, sz in (('flat 0.0425', np.full(len(P), 0.0425)), ('fp tiers', 0.0425 * MULT[np.searchsorted(E, P.m.to_numpy(), 'left')])):
    for mode in ('extras only (buy once)', 'STACK (2nd buy on both)'):
        Q = P if mode.startswith('STACK') else P[~P.both]
        s = sz[Q.index.map(lambda i: P.index.get_loc(i))] if False else (sz[[P.index.get_loc(i) for i in Q.index]])
        sol = s * (Q.r.to_numpy() + 0.006) - 0.0006
        c = pd.concat([L[['ts', 'sol']], pd.DataFrame({'ts': Q.ts.to_numpy(), 'sol': sol})]).sort_values('ts')
        print(f"F1 + fp {mode:24s} {lab:11s} net {c.sol.sum():+.2f}  max dip {dd(c.sol.to_numpy()):+.2f}  SOL at work {L['size'].sum()+s.sum():.1f}")
Lb = L[L.mint.isin(P.mint)]; Lo = L[~L.mint.isin(P.mint)]
print(f"F1 ONLY when fp agrees (skip F1-only)   net {Lb.sol.sum():+.2f}  max dip {dd(Lb.sol.to_numpy()):+.2f}  buys {len(Lb)}  | the skipped F1-only coins: {len(Lo)} net {Lo.sol.sum():+.2f}")
both = P[P.both]; s2 = 0.0425 * (both.r.to_numpy() + 0.006) - 0.0006
c = pd.concat([Lb[['ts', 'sol']], pd.DataFrame({'ts': both.ts.to_numpy(), 'sol': s2})]).sort_values('ts')
print(f"agree-only + 2nd buy on agreed coins    net {c.sol.sum():+.2f}  max dip {dd(c.sol.to_numpy()):+.2f}")
for d, g in L.assign(b=L.mint.isin(P.mint)).groupby('day'):
    print(d, f"both {g[g.b].sol.sum():+.2f} ({g.b.sum()})  F1-only {g[~g.b].sol.sum():+.2f} ({(~g.b).sum()})")
