"""Cumulative SIMULATED SOL, BASE vs CLEAN vs CLEAN+SPEC; seed 1 bold, seeds 2-4 thin; periods marked.
usage: plot.py TAG VAR1,VAR2,...   -> pnl_facspec.png"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/root/aiden-bot/research/facspec'
TAG = sys.argv[1]; VARS = ['BASE'] + [v for v in sys.argv[2].split(',') if v != 'BASE']
L = pd.read_parquet(f'{R}/legs_{TAG}.parquet', columns=['var', 'seed', 'ts', 'sol'])
cols = ['black', 'tab:blue', 'tab:red', 'tab:green', 'tab:orange']
fig, ax = plt.subplots(figsize=(14, 7.5))
for i, v in enumerate(VARS):
    for s, g in L[L['var'] == v].groupby('seed'):
        g = g.sort_values('ts'); c = g.sol.cumsum().to_numpy(); t = pd.to_datetime(g.ts, unit='s')
        dd = (c - np.maximum.accumulate(np.maximum(c, 0))).min()
        lab = f'{v} seed {s}: {c[-1]:+.2f} SOL, max DD {dd:.2f}' if s == 1 else (f'{v} seeds 2-4' if s == 2 else None)
        ax.plot(t, c, color=cols[i % len(cols)], lw=2.2 if s == 1 else 0.7, alpha=1 if s == 1 else 0.55, label=lab)
for d, n in [('2026-10-30', 'TUNE'), ('2026-11-17', 'TEST'), ('2026-11-26', 'NEW'), ('2026-12-02', '2-4 Dec (in-sample)')]:
    ax.axvline(pd.Timestamp(d), color='gray', ls='--', lw=0.8); ax.text(pd.Timestamp(d), ax.get_ylim()[1] * 0.97, ' ' + n, fontsize=9, color='gray', va='top')
ax.set_title('Two models: clean V1F + factory specialist (gate M3) - SIMULATED walk-forward, live rule, shared max 5 open')
ax.set_ylabel('cumulative SOL'); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc='lower right')
fig.tight_layout(); fig.savefig(f'{R}/pnl_facspec.png', dpi=110); print(f'{R}/pnl_facspec.png')
