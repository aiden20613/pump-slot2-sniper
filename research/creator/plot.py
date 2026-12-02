"""Chart: cumulative SOL (0.05 a buy, mean of seeds): base, base+C10, best G/H, best G/H+C10 (best = smallest mean max
drawdown over ALL among G, H, G+C10, H+C10, same pause setting as the winner). Dark style like research/rugmem/plot.py."""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.style.use('dark_background')
R = '/root/aiden-bot/research/creator'
C = pd.read_parquet(f'{R}/cum_hourly.parquet'); G = pd.read_csv(f'{R}/grid.csv')
A = G[G.period == 'ALL'].set_index('option')
cand = [o for o in A.index if o.split('+')[0].split(' ')[0] in ('G', 'H')]
best = A.loc[cand].dd.idxmax()                     # dd is negative: max = smallest drawdown
pz = ' +pause' if best.endswith(' +pause') else ''
core = best.replace(' +pause', '').replace('+C10', '')
opts = [('base' + pz, 'baseline fp (live model)', 'white', '-'), ('base+C10' + pz, 'fp + rule C10', 'tab:orange', '-'),
        (core + pz, f'{core}: fp {"+ rug-memory " if core == "H" else ""}+ creator inputs', 'tab:cyan', '-'),
        (core + '+C10' + pz, f'{core} + rule C10', 'tab:green', '-')]
t = pd.to_datetime(C.index, unit='s')
fig, ax = plt.subplots(figsize=(13, 6.5))
for o, lab, c, ls in opts:
    a = A.loc[o]
    ax.plot(t, C[o], color=c, ls=ls, lw=1.7,
            label=f'{lab}{" + pause" if pz else ""}: {a.sol_day*24:+.1f} SOL, {a.buys_day:.0f} buys/day, '
                  f'max DD {a.dd:+.2f} ({a.dd_min:+.2f}..{a.dd_max:+.2f})')
for a, b, n in (('2026-10-30', '2026-11-09', 'VAL'), ('2026-11-09', '2026-11-17', 'TEST'), ('2026-11-17', '2026-11-23', 'RECENT')):
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), alpha=0.10 if n != 'TEST' else 0.22, color='tab:blue')
    ax.text(pd.Timestamp(a) + pd.Timedelta(hours=6), ax.get_ylim()[1] * 0.97, n, va='top', fontsize=11, color='lightgray')
ax.axhline(0, color='gray', lw=.6); ax.set_ylabel('cumulative SOL at 0.05 SOL a buy (mean of 4 seeds)')
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.legend(loc='lower right', fontsize=9); ax.grid(alpha=.15)
ax.set_title('SIMULATED walk-forward (daily retrain, q98 cut), Oct 30 - Nov 22: creator-wallet inputs')
fig.tight_layout(); out = f'{R}/creator_pnl.png'; fig.savefig(out, dpi=100); print(out, 'best =', best)
