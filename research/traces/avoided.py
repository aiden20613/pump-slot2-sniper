"""Which real live rugs would 'A live edges' (seed 1) have avoided, 24 Nov 03:46 -> 27 Nov 23:59 UTC?"""
import json, re, collections, numpy as np, pandas as pd
P = pd.read_parquet('/root/aiden-bot/research/traces/picks_s1.parquet')
A = P[P.option == 'A live edges'].set_index('mint'); F = P[P.option == 'F1 (live)'].set_index('mint')
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and 1795491960 <= t['opened_at'] < 1795824000: T[t['id']] = t
X = pd.DataFrame([t for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')]).sort_values('opened_at')
X['net'] = X.net_sol.fillna(0); X['rug'] = X.ret < -0.4; X['inA'] = X.mint.isin(A.index)
fold = lambda s: re.sub(r'[^a-z0-9]', '', (s or '').lower())
X['nm'] = X.name.map(fold); X['t'] = pd.to_datetime(X.opened_at, unit='s').dt.strftime('%m-%d %H:%M')
# size change for kept trades: A size / live size
X['a_size'] = X.mint.map(A['size']); X['a_net'] = np.where(X.inA, (X.net + X.tx_costs.fillna(0) / 1e9) * X.a_size / X.size_sol - X.tx_costs.fillna(0) / 1e9, 0.0)
sk = X[~X.inA]; kp = X[X.inA]
print(f'live trades {len(X)}: rugs {int(X.rug.sum())} ({X[X.rug].net.sum():+.2f} SOL), winners {(X.ret>0).sum()}')
print(f'A skips {len(sk)}: rugs {int(sk.rug.sum())} of {int(X.rug.sum())} ({sk.rug.sum()/X.rug.sum()*100:.0f}%) worth {sk[sk.rug].net.sum():+.3f} SOL avoided; '
      f'winners {(sk.ret>0).sum()} of {(X.ret>0).sum()} worth {sk[sk.ret>0].net.sum():+.3f} SOL missed; other {int(((sk.ret<=0)&~sk.rug).sum())} worth {sk[(sk.ret<=0)&~sk.rug].net.sum():+.3f}')
print(f'rug share: all live {X.rug.mean()*100:.1f}% | A-skipped {sk.rug.mean()*100:.1f}% | A-kept {kp.rug.mean()*100:.1f}%')
print(f'kept trades: live net {kp.net.sum():+.3f} -> at A sizes {kp.a_net.sum():+.3f}')
a_only = A[(A.day >= '2026-11-24') & (A.day <= '2026-11-27') & (A.ts >= 1795491960) & ~A.index.isin(X.mint) & ~A.index.isin(F.index)]
print(f'A-only coins (live/F1 never bought): {len(a_only)}, simulated {a_only.sol.sum():+.3f} SOL, rugs {(a_only.ret<-.4).sum()} ({(a_only.ret<-.4).mean()*100:.0f}%)  [simulated, not real fills]')
print('\nby day: rugs avoided / rugs kept | winners missed')
for d, g in X.assign(d=X.t.str[:5]).groupby('d'):
    s = g[~g.inA]; print(f'  {d}: {int(s.rug.sum()):3d} avoided ({s[s.rug].net.sum():+.2f}) / {int(g[g.inA].rug.sum()):3d} kept ({g[g.inA & g.rug].net.sum():+.2f}) | {int((s.ret>0).sum()):3d} winners missed ({s[s.ret>0].net.sum():+.2f})')
print('\nfactory names (>= 3 live buys): buys, rugs, avoided rugs, missed winners, live SOL -> with A skips')
c = X.groupby('nm').filter(lambda g: len(g) >= 3).groupby('nm')
rows = sorted([(n, len(g), int(g.rug.sum()), int(g[~g.inA].rug.sum()), int((g[~g.inA].ret > 0).sum()), g.net.sum(), g[g.inA].net.sum()) for n, g in c], key=lambda r: r[5])
for r in rows[:14]: print(f'  {r[0][:18]:18s} {r[1]:3d} {r[2]:3d} {r[3]:3d} {r[4]:3d}  {r[5]:+.3f} -> {r[6]:+.3f}')
print('\nbiggest rugs avoided:'); 
for _, t in sk[sk.rug].nsmallest(8, 'net').iterrows(): print(f"  {t.t} {(t['name'] or '')[:20]:20s} size {t.size_sol} {t.ret*100:+.0f}% {t.net:+.4f}")
print('biggest winners missed:')
for _, t in sk[sk.ret > 0].nlargest(6, 'net').iterrows(): print(f"  {t.t} {(t['name'] or '')[:20]:20s} size {t.size_sol} {t.ret*100:+.0f}% {t.net:+.4f}")
print('biggest rugs NOT avoided:')
for _, t in kp[kp.rug].nsmallest(6, 'net').iterrows(): print(f"  {t.t} {(t['name'] or '')[:20]:20s} size {t.size_sol} -> A size {t.a_size} {t.ret*100:+.0f}% {t.net:+.4f}")
