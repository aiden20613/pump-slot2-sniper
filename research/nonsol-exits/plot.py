"""Charts (SIMULATED, paper). 0.05 SOL a buy, sol05 = 0.05*(ret+0.006) - 0.0006 - 0.00006, swap cost 0.
  pnl_nonsol_exits.png      cumulative SOL, TUNE + TEST + EXT, seed mean (line) with the min..max seed band (shaded):
                            panel per option (choice.json 'plot_options'), the current exit vs key exits, old picks
                            (fixed = current model's picks) vs retrained on the exit's own ret; SOL F1 for scale.
  pnl_nonsol_exits_grid.png fixed-picks grid: TEST SOL/day vs TEST max DD per exit, one panel per option.
    /root/.hermes/venvs/img/bin/python plot.py
"""
import json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
R = '/root/aiden-bot/research/nonsol-exits'
LABEL = {'tp30_sl20_120': '+30/-20/2m (now)', 'tp30_sl20_300': '+30/-20/5m', 'tp50_sl30_300': '+50/-30/5m',
         'tp100_sl60_120': '+100/-60/2m', 'tp100_sl60_300': '+100/-60/5m', 'tp15_sl10_60': '+15/-10/1m',
         'tp20_sl10_120': '+20/-10/2m', 'tp20_sl15_120': '+20/-15/2m', 'tp20_sl20_120': '+20/-20/2m',
         'tp30_sl10_120': '+30/-10/2m', 'tp30_sl20_60': '+30/-20/1m', 'tp30_sl20_30': '+30/-20/30s',
         'tp50_sl20_300': '+50/-20/5m', 'tp50_sl50_300': '+50/-50/5m', 'tp100_sl30_600': '+100/-30/10m'}
CH = json.load(open(f'{R}/choice.json'))
pk = pd.read_parquet(f'{R}/picks.parquet')
pk['sol'] = 0.05 * (pk.ret + 0.006) - 0.0006 - 0.00006
pk['t'] = pd.to_datetime(pk.ts, unit='s')
GRID = pd.date_range('2026-10-30', '2026-11-30', freq='1h')
START, END = pd.Timestamp('2026-10-30'), pd.Timestamp('2026-11-30')

def shade(ax):
    for a, b, lab, c in (('2026-10-30', '2026-11-17', 'TUNE (choices made here)', '#e8f0ff'), ('2026-11-17', '2026-11-25', 'TEST', '#fff1e0'),
                         ('2026-11-25', '2026-11-30', 'EXT (new days)', '#eef8ee')):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=c, zorder=0)
        ax.text(pd.Timestamp(a) + pd.Timedelta(hours=6), 0.99, lab, transform=ax.get_xaxis_transform(), va='top', ha='left', fontsize=8.5, color='#555', zorder=5)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    ax.axhline(0, color='k', lw=0.6); ax.grid(alpha=0.3)

def band(ax, x, label, color, ls='-', lw=1.6):
    """seed-mean cumulative (hourly) + min..max seed band; legend: total, per-seed max DD (mean, worst)."""
    curves, dds = [], []
    for s, g in x.groupby('seed'):
        g = g.sort_values('t'); y = g.sol.cumsum().to_numpy()
        dds.append((y - np.maximum.accumulate(np.r_[0, y])[1:]).min() if len(y) else 0.0)
        c = pd.Series(y, index=g.t.values).groupby(level=0).last().reindex(GRID, method='ffill').fillna(0)
        curves.append(c.to_numpy())
    C = np.array(curves); m = C.mean(0)
    ax.plot(GRID, m, color=color, ls=ls, lw=lw, label=f'{label}: {m[-1]:+.2f} SOL, DD {np.mean(dds):.2f} (worst seed {np.min(dds):.2f})')
    if len(C) > 1: ax.fill_between(GRID, C.min(0), C.max(0), color=color, alpha=0.15, lw=0)

opts = CH['plot_options']
fig, axes = plt.subplots(len(opts) + 1, 1, figsize=(14, 5.2 * (len(opts) + 1)), sharex=True)
COL = ['k', '#d62728', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b']
for ax, (v, q) in zip(axes, opts):
    shade(ax)
    sel = pk[(pk.variant == v) & (pk.q == q)]
    lines = [('fixed', 'tp30_sl20_120', 'now: +30/-20/2m', 'k', '-')]
    for i, r in enumerate(CH['plot_rules']):
        lines.append(('fixed', r, f'{LABEL[r]} old picks', COL[1 + i], ':'))
        lines.append(('retrained', r, f'{LABEL[r]} retrained', COL[1 + i], '-'))
    for src, r, lab, c, ls in lines:
        x = sel[(sel.src == src) & (sel.rule == r)]
        if len(x): band(ax, x, lab, c, ls)
    ax.set_ylabel('cumulative SOL at 0.05 / buy'); ax.legend(loc='upper left', fontsize=8)
    ax.set_title(f'SIMULATED (paper) non-SOL launches, established quotes, variant {v} {q}: exits on old picks (dotted) vs retrained '
                 f'(solid); seed mean of {sel.seed.nunique()} seeds, band = min..max seed; swap cost 0', fontsize=10)
ax = axes[-1]; shade(ax)
v, q = CH['chosen']['variant'], CH['chosen']['q']
sel = pk[(pk.variant == v) & (pk.q == q)]
band(ax, sel[(sel.src == 'fixed') & (sel.rule == 'tp30_sl20_120')], f'non-SOL {v} {q} now', 'k')
x = sel[(sel.src == CH['chosen']['src']) & (sel.rule == CH['chosen']['rule'])]
band(ax, x, f'non-SOL {v} {q} TUNE-chosen: {LABEL[CH["chosen"]["rule"]]} ({CH["chosen"]["src"]})', '#d62728')
band(ax, pk[pk.src == 'sol'], 'SOL F1 q98 (the live SOL bot, +30/-20/2m, same days)', '#7f7f7f', ls='--')
ax.set_ylabel('cumulative SOL at 0.05 / buy'); ax.legend(loc='upper left', fontsize=8)
ax.set_title('Scale: the TUNE-chosen non-SOL option vs the live SOL bot', fontsize=10)
fig.tight_layout(); fig.savefig(f'{R}/pnl_nonsol_exits.png', dpi=100)

G = pd.read_csv(f'{R}/grid.csv')
G = G[(G.src == 'fixed') & (G.period == 'TEST')]
O = [(v, q) for v in ('B', 'C') for q in ('q98', 'q99', 'q99.8')]
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
for ax, (v, q) in zip(axes.ravel(), O):
    g = G[(G.variant == v) & (G.q == q)]
    for _, r in g.iterrows():
        now = r.rule == 'tp30_sl20_120'; ex2 = r.rule in ('tp30_sl20_300', 'tp50_sl30_300', 'tp100_sl60_120', 'tp100_sl60_300')
        c = 'k' if now else ('#1f77b4' if ex2 else '#d62728')
        ax.scatter(r.dd05, r.sol05_day, s=60 if now else 35, color=c, zorder=3, marker='*' if now else 'o')
        ax.annotate(LABEL[r.rule].replace(' (now)', '*'), (r.dd05, r.sol05_day), fontsize=7.5, xytext=(3, 3), textcoords='offset points')
    ax.axhline(0, color='k', lw=0.6); ax.grid(alpha=0.3)
    ax.set_title(f'{v} {q}: fixed picks, TEST 11-17..11-24 (seed mean)', fontsize=10)
    ax.set_xlabel('max drawdown at 0.05 SOL (SOL; right = better)'); ax.set_ylabel('SOL/day at 0.05')
fig.suptitle('SIMULATED (paper): non-SOL exit grid on the CURRENT model picks (not retrained). black * = now, blue = exits2 rules, '
             'red = non-SOL-specific', fontsize=11)
fig.tight_layout(); fig.savefig(f'{R}/pnl_nonsol_exits_grid.png', dpi=100)
print('charts written')
