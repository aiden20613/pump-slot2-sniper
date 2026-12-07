"""Cumulative SOL (live rule), V1F baseline vs chosen defences; seed 1 bold, seeds 2-4 thin; periods shaded.
Top: 30 Oct-4 Dec. Bottom: zoom 26 Nov-4 Dec rebased to 0.  usage: plot.py TAG VAR1,VAR2,... ["VAR=label;..."]"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
R = '/root/aiden-bot/research/traps'
TAG = sys.argv[1]; VARS = sys.argv[2].split(','); LAB = dict(x.split('=') for x in sys.argv[3].split(';')) if len(sys.argv) > 3 else {}
L = pd.read_parquet(f'{R}/legs_{TAG}.parquet'); L = L[L['var'].isin(VARS)]
G = pd.read_csv(f'{R}/runs_{TAG}.csv')
cols = ['black', 'tab:green', 'tab:blue', 'tab:orange', 'tab:purple']
PER = [('TUNE', '2026-10-30', '2026-11-17'), ('TEST', '2026-11-17', '2026-11-26'), ('NEW', '2026-11-26', '2026-12-02'), ('2-4 Dec', '2026-12-02', '2026-12-04 14:00')]
fig, axs = plt.subplots(2, 1, figsize=(14, 11), gridspec_kw=dict(height_ratios=[3, 2]))
Z0 = pd.Timestamp('2026-11-26').timestamp()
for k, ax in enumerate(axs):
    for i, (p, a, b) in enumerate(PER):
        if k == 1 and i < 2: continue
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=['#f4f4f4', '#e6f0ff', '#fff3e0', '#ffe6e6'][i], zorder=0)
        ax.text(pd.Timestamp(a) + pd.Timedelta(hours=3), 0.97, p, transform=ax.get_xaxis_transform(), fontsize=11, va='top', weight='bold')
    for v, c in zip(VARS, cols):
        for s, g in L[L['var'] == v].groupby('seed'):
            g = g.sort_values('ts')
            if k == 1: g = g[g.ts >= Z0]
            t = pd.to_datetime(g.ts, unit='s'); y = g.sol.cumsum()
            if s == 1:
                r = G[(G['var'] == v) & (G.seed == 1)].set_index('per')
                lab = (f"{LAB.get(v, v)}  seed 1: {g.sol.sum():+.2f} SOL | max DD TUNE {r.loc['TUNE','dd']:.2f} TEST {r.loc['TEST','dd']:.2f} "
                       f"NEW {r.loc['NEW','dd']:.2f} 2-4Dec {r.loc['D2-4','dd']:.2f}") if k == 0 else f"{LAB.get(v, v)} seed 1: {g.sol.sum():+.2f} SOL since 26 Nov"
                ax.plot(t, y, color=c, lw=2.4, label=lab, zorder=3)
            else:
                ax.plot(t, y, color=c, lw=0.7, alpha=0.6, zorder=2)
    ax.grid(alpha=0.3); ax.set_ylabel('cumulative SOL' + (' since 26 Nov' if k else ''))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2 if k == 0 else 1)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    ax.legend(loc='upper left', bbox_to_anchor=(0, 0.92), fontsize=9)
axs[0].set_title('SIMULATED - V1F vs trap-wallet defences (walk-forward, live rule: tiers x 0.0425, max 5 open).\n'
                 'Bold = seed 1 (= live model), thin = seeds 2-4. 4 Dec to 13:34 UTC. 2-4 Dec partly in-sample for idea generation.')
plt.tight_layout(); plt.savefig(f'{R}/pnl_traps.png', dpi=110); print(f'{R}/pnl_traps.png')
