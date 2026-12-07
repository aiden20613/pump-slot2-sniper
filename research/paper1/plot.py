"""paper1 chart: cumulative SOL at a flat 0.05 SOL/buy, each paper model ALONE, NO pause (= live rule), max 5 open.
One panel per model: seed 1 bold, seeds 2-4 thin; periods shaded. usage: SUF=final python plot.py"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
P = '/root/aiden-bot/research/paper1'
SUF = os.environ.get('SUF', 'final')
OUT = os.environ.get('OUT', f'{P}/pnl_paper1.png')
Pk = pd.read_parquet(f'{P}/picks_{SUF}.parquet')
rank = pd.read_csv(f'{P}/rank_{SUF}.csv').model.tolist()
PER = [('TUNE', '2026-10-30', '2026-11-17', '#e8f0fb'), ('TEST', '2026-11-17', '2026-11-26', '#fdf1e2'),
       ('NEW', '2026-11-26', '2026-12-02', '#e9f7ea'), ('2 Dec', '2026-12-02', '2026-12-03', '#f6e6f6'),
       ('3 Dec*', '2026-12-03', '2026-12-04', '#eeeeee')]
COL = {1: '#1f4e9c', 2: '#d9822b', 3: '#3a9a4a', 4: '#b03a8c'}
fig, axes = plt.subplots(3, 2, figsize=(15, 12), sharex=True)
for ax, m in zip(axes.flat, rank):
    for name, a, b, c in PER:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=c, zorder=0)
    for k in sorted(Pk.seed.unique()):
        b = Pk[(Pk.model == m) & (Pk.seed == k) & (Pk.pause == 0)].sort_values('ts')
        if not len(b):
            continue
        t = pd.to_datetime(b.ts, unit='s'); c = b.pnl.cumsum().to_numpy()
        dd = (c - np.maximum.accumulate(np.concatenate([[0], c]))[1:]).min()
        ax.plot(t, c, color=COL.get(k, 'k'), lw=2.4 if k == 1 else 0.9, alpha=1 if k == 1 else 0.8,
                label=f'seed {k}: {c[-1]:+.2f} SOL, {len(b)} buys, max DD {dd:.2f}')
    ax.axhline(0, color='grey', lw=0.6)
    ax.set_title(f'{m}' + (' (busy coins, top 1%)' if m == 'ens' else ' (top 2%)'), fontsize=11, loc='left')
    ax.set_ylabel('SOL (0.05/buy)')
    ax.legend(fontsize=8, loc='upper left', frameon=True)
    ax.grid(alpha=0.25)
    ylim = ax.get_ylim()
    for name, a, b, c in PER:
        ax.text(pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2, ylim[0] + 0.03 * (ylim[1] - ylim[0]), name,
                ha='center', fontsize=7.5, color='#555')
for ax in axes[-1]:
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
fig.suptitle('SIMULATED walk-forward: each paper model ALONE, flat 0.05 SOL/buy, no weather pause (= live rule), max 5 open\n'
             'exits +30/-20/120 s at slot 2; panels ranked by worst-seed max DD (TUNE+TEST); 3 Dec* = so far today',
             fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(OUT, dpi=110)
print(OUT)
