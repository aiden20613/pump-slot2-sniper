"""Chart: cumulative SOL (4-seed mean, tiers, max 5 open) for the current exit vs the best 3 stage-2 retrained exits
(TUNE ranking order). usage: plot3.py  (reads picks2.parquet, stage2_summary.csv, stage2_order.csv)"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
O = '/root/aiden-bot/research/exits3'
PK = pd.read_parquet(f'{O}/picks2.parquet'); A = pd.read_csv(f'{O}/stage2_summary.csv'); A = A[A.cap]
order = pd.read_csv(f'{O}/stage2_order.csv').iloc[:, 0].tolist()
show = ['BASE'] + [r for r in order if r != 'BASE']
def nice(c):
    if c == 'BASE': return '+30/-20/120s NOW'
    tp, rest = c[1:].split('s'); sl, h = rest.split('h'); return f'+{tp}/-{sl}/{h}s retrained'
nseed = PK.seed.nunique()
fig, ax = plt.subplots(figsize=(13, 6.5))
cols = {'BASE': 'black'}; pal = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown']
for i, r in enumerate(show):
    x = PK[(PK.rule == r) & PK.keep].sort_values('ts')
    t = pd.to_datetime(x.ts, unit='s'); c = np.cumsum(x.sol.to_numpy()) / nseed
    g = lambda p, k: A[(A.rule == r) & (A.period == p)][k].iloc[0]
    lab = (f"{nice(r)}: TUNE {g('TUNE','sol_day'):+.2f}/d DD {g('TUNE','dd'):+.2f} | TEST {g('TEST','sol_day'):+.2f}/d DD {g('TEST','dd'):+.2f}"
           f" | NEW {g('NEW','sol_day'):+.2f}/d DD {g('NEW','dd'):+.2f}")
    ax.plot(t, c, lw=2.2 if r == 'BASE' else 1.6, color=cols.get(r, pal[(i - 1) % 6]), label=lab)
for a, b, lab, col in (('2026-10-30', '2026-11-17', 'TUNE', '#eef3fb'), ('2026-11-17', '2026-11-26', 'TEST', '#fbf3e8'), ('2026-11-26', '2026-11-30', 'NEW (unseen)', '#eafbea')):
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=col, zorder=0); ax.text(pd.Timestamp(a) + pd.Timedelta(hours=6), 0.03, lab, transform=ax.get_xaxis_transform(), va='bottom', fontsize=10, color='dimgray')
ax.axhline(0, color='gray', lw=0.6)
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
ax.set_ylabel('cumulative SOL (mean of 4 seeds)')
ax.set_title('SIMULATED - F1 top 2%, tiers 0.0425 x [0.5,1,1,1,2], max 5 open: current exit vs all 6 retrained exits (F1 retrained per exit)', fontsize=11)
ax.legend(loc='upper left', fontsize=8.5, framealpha=0.9)
ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(f'{O}/pnl_exits_tight_all.png', dpi=120)
print('saved', f'{O}/pnl_exits_tight_all.png', show)
