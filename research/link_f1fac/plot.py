"""link_f1fac charts (img venv). usage: plot.py SUF   -> pnl_f1_link.png, pnl_fac_link.png
Cumulative SOL 30 Oct -> 6 Dec, every seed (thin) + mean of seeds (thick); legend: SOL/day over all days + mean/worst max DD."""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
P = '/root/aiden-bot/research/link_f1fac'; SUF = sys.argv[1]
K = pd.read_parquet(f'{P}/picks_{SUF}.parquet', columns=['var', 'seed', 'ts', 'sol', 'tday'])
nd = K.tday.nunique()
def dd(x):
    c = np.cumsum(x); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
def panel(ax, vs, names, title):
    cols = ['tab:blue', 'tab:green', 'tab:orange', 'tab:red', 'tab:purple', 'tab:brown']
    for v, nm, c in zip(vs, names, cols):
        g = K[K['var'] == v]
        if not len(g): continue
        sl, dds = [], []
        grid = pd.date_range(pd.to_datetime(g.ts.min(), unit='s').floor('h'), pd.to_datetime(g.ts.max(), unit='s').ceil('h'), freq='h')
        curves = []
        for k, h in g.groupby('seed'):
            h = h.sort_values('ts'); t = pd.to_datetime(h.ts, unit='s'); cs = h.sol.cumsum()
            ax.plot(t, cs, color=c, lw=0.6, alpha=0.35)
            sl.append(h.sol.sum() / nd); dds.append(dd(h.sol.to_numpy()))
            curves.append(pd.Series(cs.to_numpy(), index=t).groupby(level=0).last().reindex(grid, method='ffill').fillna(0))
        ax.plot(grid, np.mean(curves, 0), color=c, lw=2.2,
                label=f'{nm}: {np.mean(sl):+.2f} SOL/day, max dip {np.mean(dds):+.2f} (worst seed {min(dds):+.2f})')
    for d, lab in (('2026-11-17', 'TEST'), ('2026-11-26', 'NEW'), ('2026-12-02', '2-6 Dec')):
        ax.axvline(pd.Timestamp(d), color='grey', ls='--', lw=0.8); ax.text(pd.Timestamp(d), ax.get_ylim()[1] * 0.95, ' ' + lab, color='grey')
    ax.axhline(0, color='k', lw=0.5); ax.grid(alpha=0.3); ax.legend(loc='upper left', fontsize=9); ax.set_ylabel('SOL'); ax.set_title(title)
ns = K.seed.nunique()
fig, ax = plt.subplots(figsize=(13, 6.5))
panel(ax, ['F1', 'F1L', 'F1LL'], ['F1 (old model)', 'F1 + all 19 link inputs', 'F1 + 4 best link inputs'],
      f'F1 with wallet-link inputs - SIMULATED, live F1 rule, 30 Oct-6 Dec, {ns} seeds (thick = mean)')
plt.tight_layout(); plt.savefig(f'{P}/pnl_f1_link.png', dpi=105); plt.close()
fig, ax = plt.subplots(2, 1, figsize=(13, 11))
for a, m in zip(ax, ('F1', 'V1F')):
    panel(a, [m, f'{m}|OLD0.2', f'{m}|LK0.2', f'{m}|LX0.2', f'{m}|OLD0.3', f'{m}|LK0.3'],
          [f'{m} no veto', 'old detector veto 0.2', 'new detector (link) veto 0.2', 'new detector (link+factory) 0.2',
           'old detector veto 0.3', 'new detector (link) veto 0.3'],
          f'{m} + factory veto (skip buy if P >= line) - SIMULATED, 30 Oct-6 Dec, {ns} seeds (thick = mean)')
plt.tight_layout(); plt.savefig(f'{P}/pnl_fac_link.png', dpi=100); plt.close()
print('charts written')
