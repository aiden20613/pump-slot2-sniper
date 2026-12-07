"""Chart: cumulative SOL, REAL trades (top) and SIMULATED live rule with purple (middle, 2-seed mean) + drop from peak (bottom).
Rules: OFF, best nightly factory, hourly factory, hourly any-rug (thresholds from env RULES).  -> pnl_fastrug.png"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/root/aiden-bot/research/fastrug'
RULES = os.environ.get('RULES', 'OFF,OLD_N_none 0.2,OLD_H_none 0.2,GEN_H_hl24 0.3').split(',')
NAMES = {'OFF': 'no filter (OFF)', 'OLD_N_none': 'factory model, NIGHTLY', 'OLD_H_none': 'factory model, HOURLY', 'GEN_H_hl24': 'any-rug model, HOURLY'}
COL = {'OFF': 'black', 'OLD_N_none': 'tab:blue', 'OLD_H_none': 'tab:red', 'GEN_H_hl24': 'tab:green'}
def nm(r):
    if r == 'OFF': return NAMES['OFF']
    v, t = r.rsplit(' ', 1); return f'{NAMES[v]} {t}'
CR = {'OFF': 'black', 'OLD_N_none 0.2': 'tab:blue', 'OLD_H_none 0.2': 'tab:red', 'GEN_H_hl24 0.2': 'tab:green', 'GEN_H_hl24 0.3': 'tab:orange'}
def col(r): return CR.get(r, COL[r.split(' ')[0]])
def dd(c):
    return float((c - np.maximum.accumulate(np.maximum(c, 0))).min())
fig, ax = plt.subplots(3, 1, figsize=(12, 12), gridspec_kw=dict(height_ratios=[3, 3, 1.6]))
# REAL
X = pd.read_parquet(f'{R}/real_legs.parquet').sort_values('at')
t = pd.to_datetime(X['at'], unit='s')
act = X[X.src == 'real']; c = act.net.cumsum().to_numpy()
ax[0].plot(pd.to_datetime(act['at'], unit='s'), c, color='grey', lw=1.2, ls=':', label=f'actually traded: {c[-1]:+.2f} SOL, DD {dd(c):+.2f}')
for r in RULES:
    if r == 'OFF':
        keep = np.ones(len(X), bool); lab = nm(r)
    else:
        v, th = r.rsplit(' ', 1); th = float(th)
        cols = [k for k in X.columns if k.startswith(f'p_{v}_s')]
        keep = ~(X[cols[0]].fillna(0) >= th).to_numpy(); lab = nm(r) + f' (seed {cols[0][-1]})'
    c = X.net.where(keep, 0).cumsum().to_numpy()
    ax[0].plot(t, c, color=col(r), lw=1.6, label=f'{lab}: {c[-1]:+.2f} SOL, DD {dd(c):+.2f}')
ax[0].set_title('REAL live trades 26 Nov -> 2 Dec (both buys; coins the live filter skipped added back at would-be)')
# SIM
C = pd.read_parquet(f'{R}/curves_final.parquet')
grid = pd.date_range('2026-11-26', '2026-12-02 12:00', freq='10min')
gs = np.asarray((grid - pd.Timestamp('1970-01-01')) // pd.Timedelta('1s'), dtype=float)
for r in RULES:
    S = C[C.rule == r]; curves = []
    for s, g in S.groupby('seed'):
        g = g.sort_values('ts'); cs = g.sol.cumsum().to_numpy()
        i = np.searchsorted(g.ts.to_numpy(), gs, 'right') - 1
        curves.append(np.where(i >= 0, cs[np.maximum(i, 0)], 0.0))
    m = np.mean(curves, axis=0); dds = [dd(c) for c in curves]
    ax[1].plot(grid, m, color=col(r), lw=1.8, label=f'{nm(r)}: {m[-1]/6.5:+.2f} SOL/day, DD seeds {" / ".join(f"{d:+.2f}" for d in dds)}')
    ax[2].plot(grid, m - np.maximum.accumulate(np.maximum(m, 0)), color=col(r), lw=1.4)
ax[1].set_title('SIMULATED live rule (F1 tiers + purple 2nd buy, max 5 open), 26 Nov -> 2 Dec 12:00 UTC, mean of 2 seeds')
ax[2].set_title('SIMULATED: drop from peak (SOL, 2-seed mean)')
for a in ax:
    a.axhline(0, color='k', lw=0.5); a.grid(alpha=0.3); a.set_ylabel('SOL')
    a.axvline(pd.Timestamp('2026-12-01 16:12'), color='purple', lw=0.8, ls='--')
ax[0].legend(fontsize=9, loc='upper left'); ax[1].legend(fontsize=9, loc='upper left')
plt.tight_layout(); plt.savefig(f'{R}/pnl_fastrug.png', dpi=110); print('saved')
