"""All rug-filtering research variants in one chart (seed 1 = production seed; mean of 4 seeds in the table)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/root/aiden-bot/research'
V = [  # (file, var, label, color, style)
    ('facgate', 'BASE', 'V1F now (BASE)', 'black', '-'),
    ('facgate', 'FIX25', 'V1F fixed line 0.025 (only PASS)', 'tab:blue', '-'),
    ('traps', 'D_T10_40', 'trap wallets: no 2x on trap coins', 'tab:olive', '--'),
    ('facgate', 'CLEAN_DP30', 'factory gate P>=0.3 + clean model', 'tab:orange', '-'),
    ('facgate', 'RECUT_DP20+MB50+TRAPT', 'wide factory gate + clean line (safety)', 'tab:red', '-'),
    ('facspec', 'RS_M3_q98_x1', 'V1F + clean line + factory specialist', 'tab:purple', '-'),
    ('facspec', 'CS_M3_q98_x1', 'clean model + factory specialist', 'tab:pink', '--'),
    ('rwfix', 'B+C@25', 'wallet fix B+C, line 0.025', 'tab:green', '--'),
    ('rwfix', 'D@25', 'wallet fix D, line 0.025', 'tab:cyan', '--'),
    ('buyseq', 'NSCS5_q98', 'per-slot BUY model (no V1F score)', 'tab:brown', ':'),
]
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'), '2-4Dec': ('2026-12-02', '2026-12-04')}
ND = {'TUNE': 18, 'TEST': 9, 'NEW': 6, '2-4Dec': 2.57}
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
cache = {}
fig, ax = plt.subplots(figsize=(14, 7.5))
print(f"{'variant':42s} " + ' '.join(f'{p:>16s}' for p in PER) + '   (SOL/day | worst drop, mean of seeds)')
for f, var, lab, col, ls in V:
    if f not in cache: cache[f] = pd.read_parquet(f'{R}/{f}/legs_final.parquet')
    x = cache[f]; x = x[x['var'] == var].copy()
    if 'seed' not in x: x['seed'] = 1
    dcol = 'tday' if 'tday' in x else 'day'
    x = x[x[dcol] >= '2026-10-30']
    s1 = x[x.seed == x.seed.min()].sort_values('ts')
    ax.plot(pd.to_datetime(s1.ts, unit='s'), s1.sol.cumsum(), color=col, ls=ls, lw=2.4 if var in ('BASE', 'FIX25') else 1.6, label=lab)
    cells = []
    for p, (a, b) in PER.items():
        r = []
        for sd, g in x.groupby('seed'):
            g = g[(g[dcol] >= a) & (g[dcol] <= b)].sort_values('ts'); r.append((g.sol.sum() / ND[p], dd(g.sol.to_numpy())))
        r = np.array(r); cells.append(f'{r[:,0].mean():+.2f} {r[:,1].mean():+.2f}')
    print(f'{lab:42s} ' + ' '.join(f'{c:>16s}' for c in cells) + f'   seeds {x.seed.nunique()}')
for d, t in (('2026-11-17', 'TEST'), ('2026-11-26', 'rug week'), ('2026-12-02', '2-4 Dec*')):
    ax.axvline(pd.Timestamp(d), color='grey', ls=':'); ax.text(pd.Timestamp(d), ax.get_ylim()[1] * 0.97, ' ' + t, color='grey')
ax.axhline(0, color='k', lw=.5); ax.grid(alpha=.3); ax.legend(loc='upper left', fontsize=9); ax.set_ylabel('cumulative SOL (base size 0.0425, seed 1)')
ax.set_title('SIMULATED: all rug-filtering variants vs V1F, 30 Oct -> 4 Dec 13:34 UTC (seed 1; *2-4 Dec in-sample)')
plt.tight_layout(); plt.savefig(f'{R}/live/pnl_all_rugfilters.png', dpi=100)
