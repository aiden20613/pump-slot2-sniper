"""P&L charts (SIMULATED, seed 22, 0.05 SOL a buy, sol05 = 0.05*(ret+0.006) - 0.0006 - 0.00006, swap cost 0).
    python plot.py BEST            (BEST = option name of the best q98 variant, e.g. 'B q98')
"""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
R = '/root/aiden-bot/research/nonsol-live'
best = sys.argv[1]; best99 = best.replace('q98', 'q99')
pk = pd.read_parquet(f'{R}/picks.parquet')
pk = pk[pk.seed == 22].copy()
pk['sol'] = 0.05 * (pk.ret + 0.006) - 0.0006 - 0.00006
pk['t'] = pd.to_datetime(pk.ts, unit='s')
ndays = 26
def shade(ax):
    for a, b, lab, c in (('2026-10-30', '2026-11-09', 'VAL', '#e8f0ff'), ('2026-11-09', '2026-11-17', 'TEST', '#fff1e0'),
                         ('2026-11-17', '2026-11-25', 'RECENT (daily)', '#eef8ee')):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=c, zorder=0)
        ax.text(pd.Timestamp(a) + pd.Timedelta(hours=6), 0.99, lab, transform=ax.get_xaxis_transform(), va='top', ha='left', fontsize=9, color='#555', zorder=5)
    ax.axvline(pd.Timestamp('2026-11-23'), color='red', lw=0.8, ls=':')
    ax.text(pd.Timestamp('2026-11-23 01:00'), 0.03, 'SOL crash day 11-23', transform=ax.get_xaxis_transform(), fontsize=8, color='red', rotation=90)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax.axhline(0, color='k', lw=0.6); ax.grid(alpha=0.3)
def line(ax, x, label, **kw):
    x = x.sort_values('t'); y = x.sol.cumsum().to_numpy()
    dd = (y - np.maximum.accumulate(np.r_[0, y])[1:]).min() if len(y) else 0
    ax.step(np.r_[[pd.Timestamp('2026-10-30')], x.t.values], np.r_[0, y], where='post',
            label=f'{label}: {y[-1] if len(y) else 0:+.2f} SOL, {len(x)/ndays:.0f} buys/day, {x.ret.mean()*100:+.2f}%/buy, max DD {dd:.2f}', **kw)

fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 10), sharex=True, gridspec_kw=dict(height_ratios=[3, 2]))
VARS = (('A q98 (NS cut)', 'A live-as-is (SOL-trained), q98 of non-SOL', '#1f77b4'),
        ('A q98 (SOL cut)', "A live-as-is, the SOL cutoff (literal live bot)", '#9ecae1'),
        ('B q98', 'B non-SOL trained, q98', '#d62728'), ('C q98', 'C pooled, q98', '#2ca02c'),
        (best99, f'best ({best.split()[0]}) at q99 (top 1%)', '#ff7f0e'))
shade(ax)
for o, lab, c in VARS:
    line(ax, pk[pk.option == o], lab, color=c, lw=1.6)
ax.set_ylabel('cumulative SOL at 0.05 SOL a buy'); ax.legend(loc='lower left', fontsize=8.5)
ax.set_title('SIMULATED (paper): live F1 rule on NON-SOL launches (established quotes only), seed 22, daily retrain, swap cost 0')
shade(ax2)
for o, lab, c in VARS[2:3] + VARS[4:]:
    line(ax2, pk[pk.option == o], lab, color=c, lw=1.6)
line(ax2, pk[pk.option == 'SOL F1 q98'], 'SOL F1 q98 (the live bot on SOL coins, same days)', color='k', lw=1.2, ls='--')
ax2.set_ylabel('cumulative SOL at 0.05'); ax2.legend(loc='upper left', fontsize=8.5)
ax2.set_title('Same scale as the live SOL bot (SOL F1 walk-forward, seed 22)', fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/pnl_nonsol_live.png', dpi=110)

fig, ax = plt.subplots(figsize=(13, 6.5))
shade(ax)
b = pk[pk.option == best]
cols = {'TTWO': '#d62728', 'SPCX': '#1f77b4', 'PUMP': '#2ca02c', 'USDC': '#9467bd', 'xStocks': '#ff7f0e',
        'memecoin-quote': '#8c564b', 'other': '#7f7f7f'}
for q, g in sorted(b.groupby('qgroup'), key=lambda kv: -len(kv[1])):
    line(ax, g, q, color=cols.get(q, 'k'), lw=1.6)
line(ax, b, f'{best} all quotes', color='k', lw=1.0, ls='--')
ax.set_ylabel('cumulative SOL at 0.05 SOL a buy'); ax.legend(loc='upper left', fontsize=8.5)
ax.set_title(f'SIMULATED (paper): {best} on non-SOL launches split by quote group, seed 22, swap cost 0')
fig.tight_layout(); fig.savefig(f'{R}/pnl_nonsol_live_quotes.png', dpi=110)
print('charts written')
