"""Real live trades check (dry=false, probe=false, last row per id, chain_net_sol; legs via stack.leg) 24 Nov 00:00 -> 2 Dec 00:00 UTC
(the research detector scores exist only through 1 Dec: launch tables/features of 2 Dec are exported tonight).
A) skip rule applied to the real trades (both legs dropped) with research seed-1 detectors OLD / N1 / N2 at 0.2..0.5.
B) live window 1 Dec 16:12:35 -> 2 Dec 00:00 (old detector ON live at 0.3): OFF = real trades + coins the live model vetoed, valued
   at their tier size from data/outcomes.jsonl (no 2nd leg: purple started 2 Dec 03:57); each new variant = OFF minus coins with P >= thr.
C) 2 Dec 00:00 -> now: actual only (no new-model scores possible yet).
-> livecheck.txt, live_legs.parquet"""
import json, time, numpy as np, pandas as pd
R = '/root/aiden-bot/research/fac2'
S0 = 1795478400          # 24 Nov 00:00 UTC
SF = 1796141555          # 1 Dec 16:12:35 UTC session start with FAC_MODEL=1
E1 = 1796169600          # 2 Dec 00:00 UTC
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe'): T[t['id']] = t
rows = []
for t in T.values():
    if t['opened_at'] < S0 or t['state'] not in ('closed', 'failed', 'stranded'): continue
    net = t.get('chain_net_sol'); net = t.get('net_sol') if net is None else net
    rows.append(dict(id=t['id'], mint=t['mint'], name=t.get('name'), at=t['opened_at'], t0=t['t0'], leg=(t.get('stack') or {}).get('leg', 1),
                     net=net or 0.0, ret=t.get('ret'), size=t.get('size_sol'), state=t['state']))
L = pd.DataFrame(rows).sort_values('at').reset_index(drop=True)
LAB = pd.read_parquet(f'{R}/cache_m/labels.parquet', columns=['mint', 'fac_old', 'v2', 'ret']).drop_duplicates('mint').set_index('mint')
L['fac'] = (LAB.fac_old.reindex(L.mint) == 1).to_numpy(); L['v2'] = (LAB.v2.reindex(L.mint) == 1).to_numpy()
L['rug'] = L.ret.fillna(0) < -0.4
VARS = ['OLD', 'N1', 'N2']; THR = [0.2, 0.3, 0.4, 0.5]
for v in VARS:
    P = pd.read_parquet(f'{R}/cache/det/{v}_s1.parquet', columns=['mint', 'p']).drop_duplicates('mint').set_index('mint').p
    L['p_' + v] = P.reindex(L.mint).to_numpy()
L.to_parquet(f'{R}/live_legs.parquet')
def dd(x):
    c = np.cumsum(x); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
out = []
pr = lambda s: (print(s), out.append(s))
pr(time.strftime('now %d %b %H:%M UTC', time.gmtime()))
A = L[L["at"] < E1]
pr(f'\nA) REAL trades 24 Nov 00:00 -> 2 Dec 00:00: {len(A)} legs ({(A.leg == 2).sum()} 2nd legs), scored by research detector: {A.p_N1.notna().mean():.0%}')
pr('skip rule on real trades (both legs dropped), research seed-1 detectors; net SOL, max DD, legs skipped (rug legs / old-factory / v2 among them)')
pr(f"{'rule':10s} {'net':>7s} {'maxDD':>7s} {'kept':>5s} {'skip':>5s} {'skipRug':>7s} {'skFac':>5s} {'skV2':>5s} {'skipSOL':>8s}")
def line(nm, keep, D):
    k = D[keep]; s = D[~keep]
    pr(f"{nm:10s} {k.net.sum():+7.3f} {dd(k.net.to_numpy()):+7.3f} {len(k):5d} {len(s):5d} {int(s.rug.sum()):7d} {int(s.fac.sum()):5d} {int(s.v2.sum()):5d} {s.net.sum():+8.3f}")
line('OFF(real)', np.ones(len(A), bool), A)
for v in VARS:
    for th in THR: line(f'{v} {th}', ~(A['p_' + v].fillna(0) >= th).to_numpy(), A)
# per day for the best candidates
pr('\nper day net (real OFF vs skip rules at 0.3/0.4)')
A = A.assign(day=pd.to_datetime(A['at'], unit='s').dt.strftime('%m-%d'))
cols = {'OFF': np.ones(len(A), bool)}
for v in VARS:
    for th in (0.3, 0.4): cols[f'{v} {th}'] = ~(A['p_' + v].fillna(0) >= th).to_numpy()
Dt = pd.DataFrame({k: A.net.where(m, 0.0) for k, m in cols.items()}).groupby(A.day).sum()
pr(Dt.round(3).to_string())
# ---- B) live window since the factory model went ON
Dd = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if SF <= (d.get('at') or 0) < E1 and d.get('want'): Dd[d['mint']] = d
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= SF - 300: O[o['mint']] = o
mult = [.5, 1, 1, 1, 2]; edges = [0.0065, 0.0155, 0.0292, 0.0549]
size = lambda d: 0.0425 * mult[sum(1 for e in edges if d['score'] - d['cut'] > e)]
V = [d for d in Dd.values() if 'factory model' in str(d.get('why'))]
vr = pd.DataFrame([dict(mint=d['mint'], name=d.get('name'), at=d['at'], net=size(d) * (O[d['mint']]['ret'] + 0.006) - 0.0006, ret=O[d['mint']]['ret'],
                        leg=1, live_p=d.get('fac_p')) for d in V if d['mint'] in O])
B = L[(L["at"] >= SF) & (L["at"] < E1)].copy(); B['live_p'] = B.mint.map({m: d.get('fac_p') for m, d in Dd.items()}); B['vetoed_live'] = False
vr['vetoed_live'] = True; vr['rug'] = vr.ret < -0.4
for v in VARS:
    P = pd.read_parquet(f'{R}/cache/det/{v}_s1.parquet', columns=['mint', 'p']).drop_duplicates('mint').set_index('mint').p
    vr['p_' + v] = P.reindex(vr.mint).to_numpy()
vr['fac'] = (LAB.fac_old.reindex(vr.mint) == 1).to_numpy(); vr['v2'] = (LAB.v2.reindex(vr.mint) == 1).to_numpy()
W = pd.concat([B, vr], ignore_index=True).sort_values('at').reset_index(drop=True)
pr(f'\nB) LIVE window 1 Dec 16:12 -> 2 Dec 00:00 (old detector ON at 0.3, single legs): real bought {len(B)} legs, live-vetoed {len(V)} ({len(vr)} with result)')
pr(f"{'rule':22s} {'net':>7s} {'maxDD':>7s} {'kept':>5s} {'skip':>5s} {'skipRug':>7s} {'skFac':>5s} {'skV2':>5s} {'skipSOL':>8s}")
def line2(nm, keep):
    k = W[keep]; s = W[~keep]
    pr(f"{nm:22s} {k.net.sum():+7.3f} {dd(k.net.to_numpy()):+7.3f} {len(k):5d} {len(s):5d} {int(s.rug.sum()):7d} {int(s.fac.sum()):5d} {int(s.v2.sum()):5d} {s.net.sum():+8.3f}")
line2('OFF (no detector)', np.ones(len(W), bool))
line2('live old 0.3 (actual)', ~W.vetoed_live.to_numpy())
for v in VARS:
    for th in THR: line2(f'{v} {th} (research)', ~(W['p_' + v].fillna(0) >= th).to_numpy())
pr(f'research OLD s1 vs live fac_p on the same coins: corr {W[["p_OLD", "live_p"]].corr().iloc[0, 1]:.2f}, same veto at 0.3: {((W.p_OLD >= .3) == (W.live_p >= .3)).mean():.0%}')
# ---- C) 2 Dec
Cc = L[L["at"] >= E1]
pr(f'\nC) 2 Dec 00:00 -> now (real, both legs): {len(Cc)} legs, net {Cc.net.sum():+.3f}, max DD {dd(Cc.net.to_numpy()):+.3f}, rug legs {int(Cc.rug.sum())}; new-model scores not possible until tonight\'s export')
open(f'{R}/livecheck.txt', 'w').write('\n'.join(out) + '\n')
