"""Pure F1 vs F1+purple vs V1F(+purple) [and V1F alone], 4 seeds, from research/f1fix legs_final (no factory veto),
same periods. Pure = leg 1 only (purple's 2nd legs removed; cap effect of removing them ignored -> tiny)."""
import numpy as np, pandas as pd
L = pd.read_parquet('/root/aiden-bot/research/f1fix/legs_final.parquet', columns=['day', 'ts', 'sol', 'leg', 'var', 'seed', 'rug', 'size'])
PER = {'TUNE 30Oct-16Nov': ('2026-10-30', '2026-11-16'), 'TEST 17-25Nov': ('2026-11-17', '2026-11-25'),
       'NEW 26Nov-1Dec': ('2026-11-26', '2026-12-01'), '2 Dec (to 12:57)': ('2026-12-02', '2026-12-02')}
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0
ROWS = (('pure F1', 'V0', True), ('F1 + purple', 'V0', False), ('V1F alone', 'V1F', True), ('V1F + purple (live)', 'V1F', False))
for p, (a, b) in PER.items():
    nd = len(pd.date_range(a, b)) if b < '2026-12-02' else 12.95 / 24
    print(f'== {p}')
    for lab, v, pure in ROWS:
        r = []
        for s in (1, 2, 3, 4):
            g = L[(L['var'] == v) & (L.seed == s) & (L.day >= a) & (L.day <= b)]
            if pure: g = g[g.leg == 1]
            g = g.sort_values('ts'); r.append((g.sol.sum() / nd, dd(g.sol.to_numpy()), len(g) / nd, g.rug.mean() * 100, g['size'].sum() / nd))
        r = np.array(r)
        print(f'  {lab:20s} SOL/day {r[:,0].mean():+.2f}  dip {r[:,1].mean():+.2f} (worst {r[:,1].min():+.2f})  buys/day {r[:,2].mean():4.0f}  rugs {r[:,3].mean():3.0f}%  SOL in/day {r[:,4].mean():5.1f}  profit/|dip| {r[:,0].mean()/abs(r[:,1].mean()):.2f}')
