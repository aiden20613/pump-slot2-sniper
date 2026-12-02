import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
O = '/root/.hermes/cache/scratch/namecap'
C = pd.read_parquet(f'{O}/cum_hourly.parquet'); G = pd.read_csv(f'{O}/grid.csv').set_index('variant')
idx = pd.to_datetime(C.index, unit='s', utc=True)
L = [('D baseline', 'black', 'baseline (no rule)'), ('B nodouble R1', 'tab:green', 'B: no x2 if name bought in last 60 min'),
     ('C cap5/30m name + R1', 'tab:blue', 'C: B + max 5 same-name buys / 30 min'), ('C cap2/60m name + R1', 'tab:red', 'C: B + max 2 same-name buys / 60 min')]
fig, ax = plt.subplots(figsize=(13, 6.5))
ax.axvspan(pd.Timestamp('2026-10-30', tz='UTC'), pd.Timestamp('2026-11-17', tz='UTC'), color='0.93', zorder=0)
ax.axvspan(pd.Timestamp('2026-11-17', tz='UTC'), pd.Timestamp('2026-11-26', tz='UTC'), color='#fde9d9', zorder=0)
for v, col, lab in L:
    g = G.loc[v]
    ax.plot(idx, C[v].values, color=col, lw=2 if v == 'D baseline' else 1.6,
            label=f'{lab}\n  TEST {g.TEST_sol_day:+.3f}/day, DD {g.TEST_dd:.3f} (worst seed {g.TEST_dd_worst_seed:.3f}) | TUNE {g.TUNE_sol_day:+.3f}/day, DD {g.TUNE_dd:.3f}')
ymax = ax.get_ylim()[1]
ax.text(pd.Timestamp('2026-11-07', tz='UTC'), ymax * 0.97, 'TUNE 30 Oct-16 Nov', ha='center', va='top', color='0.4')
ax.text(pd.Timestamp('2026-11-21 12:00', tz='UTC'), ymax * 0.97, 'TEST 17-25 Nov', ha='center', va='top', color='0.4')
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.set_ylabel('cumulative SOL (4-seed mean)'); ax.grid(alpha=0.3)
ax.set_title('SIMULATED - live F1 top 2%, score-tier sizing (0.0425 x [0.5,1,1,1,2]), +30/-20/120 s\nper-name caps and "no double on repeat names"', fontsize=11)
ax.legend(loc='upper left', fontsize=8.5, frameon=True, bbox_to_anchor=(0.0, 0.92))
fig.tight_layout(); fig.savefig('/root/.hermes/cache/scratch/clf/pnl_namecap.png', dpi=110)
print('ok')
