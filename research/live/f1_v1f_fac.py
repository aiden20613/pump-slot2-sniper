"""(1) Replay graph: pure F1 / F1+factory0.2 / V1F / V1F+factory0.2 (NO purple: leg 1 only), 4 seeds, from research/hotfix
legs_final (30 Oct -> 2 Dec 17:30). (2) Recent hours from today's f1-replay (models live used), factory P from replay (F1 picks),
live decisions (V1F picks after 15:42) and hotfix det (seed 1) for the rest."""
import json, time, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
L = pd.read_parquet('/root/aiden-bot/research/hotfix/legs_final.parquet', columns=['day', 'ts', 'sol', 'leg', 'var', 'seed', 'rug'])
L = L[(L.leg == 1) & L['var'].isin(['V0|off', 'V0|f0.2', 'V1F|off', 'V1F|f0.2'])]
NAME = {'V0|off': 'pure F1', 'V0|f0.2': 'F1 + factory 0.2', 'V1F|off': 'pure V1F', 'V1F|f0.2': 'V1F + factory 0.2'}
COL = {'V0|off': 'tab:blue', 'V0|f0.2': 'tab:cyan', 'V1F|off': 'tab:green', 'V1F|f0.2': 'tab:olive'}
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0
PER = {'TUNE 30Oct-16Nov': ('2026-10-30', '2026-11-16', 18), 'TEST 17-25Nov': ('2026-11-17', '2026-11-25', 9),
       'NEW 26Nov-1Dec': ('2026-11-26', '2026-12-01', 6), '2 Dec to 17:30': ('2026-12-02', '2026-12-02', 17.5 / 24)}
print('REPLAY (simulated, no purple, 4 seeds): SOL/day | max dip mean (worst)')
for p, (a, b, nd) in PER.items():
    print('==', p)
    for v in NAME:
        r = []
        for s in (1, 2, 3, 4):
            g = L[(L['var'] == v) & (L.seed == s) & (L.day >= a) & (L.day <= b)].sort_values('ts'); r.append((g.sol.sum() / nd, dd(g.sol.to_numpy()), g.rug.mean() * 100))
        r = np.array(r); print(f'  {NAME[v]:18s} {r[:,0].mean():+.2f}/day  dip {r[:,1].mean():+.2f} ({r[:,1].min():+.2f})  rugs {r[:,2].mean():3.0f}%')
fig, ax = plt.subplots(2, 1, figsize=(13, 10))
for v in NAME:
    for s in (1, 2, 3, 4):
        g = L[(L['var'] == v) & (L.seed == s) & (L.day >= '2026-11-17')].sort_values('ts')
        ax[0].plot(pd.to_datetime(g.ts, unit='s'), g.sol.cumsum(), color=COL[v], lw=1.8 if s == 1 else 0.7, alpha=1 if s == 1 else 0.4, label=NAME[v] + ' (4 seeds)' if s == 1 else None)
ax[0].set_title('REPLAY (simulated), no purple, 17 Nov -> 2 Dec 17:30 UTC'); ax[0].legend(loc='upper left'); ax[0].grid(alpha=.3); ax[0].axhline(0, color='k', lw=.5)
# (2) recent hours
R = [json.loads(l) for l in open('/root/aiden-bot/research/live/replay_1202b.jsonl')]
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= 1796169600 - 300: O[o['mint']] = o['ret']
FP = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if (d.get('t0') or 0) >= 1796169600 and d.get('fac_p') is not None: FP[d['mint']] = d['fac_p']
det = pd.read_parquet('/root/aiden-bot/research/hotfix/cache/det/OLD_s1_1202.parquet', columns=['mint', 'p']).set_index('mint').p.to_dict()
E = [0.0065, 0.0155, 0.0292, 0.0549]; MU = [.5, 1, 1, 1, 2]
def ev(model, fac):
    out = []; miss = 0
    for r in R:
        if r['mint'] not in O: continue
        s, c = (r['score'], r['cut']) if model == 'f1' else ((r.get('f1fix') or {}).get('s'), r['f1fix']['cut'])
        if s is None or s < c: continue
        p = (r.get('fac') or {}).get('p')
        if p is None: p = FP.get(r['mint'], det.get(r['mint']))
        if p is None: miss += 1
        if fac and p is not None and p >= 0.2: continue
        out.append((r['t0'], 0.0425 * MU[int(np.searchsorted(E, s - c, 'left'))] * (O[r['mint']] + 0.006) - 0.0006, O[r['mint']]))
    return sorted(out), miss
END = max(r['t0'] for r in R)
print(f'\nRECENT (today 2 Dec, replay with the models live used, recorded results, no purple; to {time.strftime("%H:%M", time.gmtime(END))} UTC)')
for a, lab in ((1796169600, 'whole day 00:00'), (1796226139, 'since 15:42'), (1796247222, 'since 18:53'), (END - 6 * 3600, 'last 6 h'), (END - 3 * 3600, 'last 3 h')):
    print('==', lab)
    for (m, f), nm in ((('f1', 0), 'pure F1'), (('f1', 1), 'F1 + factory 0.2'), (('fix', 0), 'pure V1F'), (('fix', 1), 'V1F + factory 0.2')):
        e, miss = ev(m, f); e = [x for x in e if x[0] >= a]; v = [x[1] for x in e]
        print(f'  {nm:18s} coins {len(e):3d} rugs {np.mean([x[2] < -.4 for x in e])*100 if e else 0:3.0f}%  net {sum(v):+.3f}  max dip {dd(v):+.3f}' + (f'  (no factory P: {miss})' if f else ''))
for (m, f), nm, col in ((('f1', 0), 'pure F1', 'tab:blue'), (('f1', 1), 'F1 + factory 0.2', 'tab:cyan'), (('fix', 0), 'pure V1F', 'tab:green'), (('fix', 1), 'V1F + factory 0.2', 'tab:olive')):
    e, _ = ev(m, f); ax[1].plot(pd.to_datetime([x[0] for x in e], unit='s'), np.cumsum([x[1] for x in e]), color=col, lw=1.8, label=nm)
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and 1796169600 <= t['opened_at'] <= END: T[t['id']] = t
X = sorted([t for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')], key=lambda t: t['opened_at'])
ax[1].plot(pd.to_datetime([t['opened_at'] for t in X], unit='s'), np.cumsum([t.get('chain_net_sol', t.get('net_sol')) or 0 for t in X]), color='black', lw=2.2, label='REAL live (settings changed during the day)')
ax[1].set_title('TODAY 2 Dec: replay of each rule on the same coins (no purple) vs REAL'); ax[1].legend(loc='lower left'); ax[1].grid(alpha=.3); ax[1].axhline(0, color='k', lw=.5)
plt.tight_layout(); plt.savefig('/root/aiden-bot/research/live/pnl_f1_v1f_fac.png', dpi=105)
