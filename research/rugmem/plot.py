"""Chart: cumulative SOL (0.05 a buy, mean of seeds) over OOS days, one line per main option. + compact table."""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
R = '/root/aiden-bot/research/rugmem'; tag = sys.argv[1] if len(sys.argv) > 1 else ''
C = pd.read_parquet(f'{R}/cum_hourly.parquet'); G = pd.read_csv(f'{R}/grid.csv')
t = pd.to_datetime(C.index, unit='s')
opts = [('base', 'baseline fp (pause off)', 'k', '-'), ('base +pause', 'baseline fp + weather pause', 'gray', '--'),
        ('base+A10', 'A: own-pick rug memory 10 min', 'tab:blue', '-'), ('base+C10', 'C: any-launch rug memory 10 min', 'tab:orange', '-'),
        ('F1', 'F: fp + fast rug-memory inputs', 'tab:green', '-'), ('F1+A10', 'F + A 10 min', 'tab:purple', '-')]
fig, ax = plt.subplots(figsize=(13, 6.5))
for o, lab, c, ls in opts:
    a = G[(G.option == o) & (G.period == 'ALL')].iloc[0]
    ax.plot(t, C[o], color=c, ls=ls, lw=1.6, label=f'{lab}: {a.sol_day*24:+.1f} SOL, {a.buys_day:.0f} buys/day, max DD {a.dd:+.2f}')
for a, b, n in (('2026-10-30', '2026-11-09', 'VAL'), ('2026-11-09', '2026-11-17', 'TEST'), ('2026-11-17', '2026-11-23', 'RECENT')):
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), alpha=0.06 if n != 'TEST' else 0.12, color='tab:blue')
    ax.text(pd.Timestamp(a) + pd.Timedelta(hours=6), ax.get_ylim()[1] * 0.97, n, va='top')
ax.axhline(0, color='gray', lw=.6); ax.set_ylabel('cumulative SOL at 0.05 SOL a buy (mean of seeds)')
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.legend(loc='upper left', fontsize=9)
ax.set_title(f'SIMULATED walk-forward (daily retrain, q98 cut), Oct 30 - Nov 22 {tag}')
fig.tight_layout(); out = f'{R}/rugmem_pnl{"_" + tag.replace(" ", "") if tag else ""}.png'; fig.savefig(out, dpi=100); print(out)
