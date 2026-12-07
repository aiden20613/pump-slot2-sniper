"""fplink chart: cumulative SOL (flat 0.05/buy, crash pause ON = live fp rule, max 5 open), FP vs FP+LINK variants,
one panel per seed. usage: SUF=final OUT=... python plot.py"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
P = '/root/aiden-bot/research/fplink'
SUF = os.environ.get('SUF', 'final'); OUT = os.environ.get('OUT', f'{P}/pnl_fplink.png')
Pk = pd.read_parquet(f'{P}/picks_{SUF}.parquet'); Pk = Pk[Pk.pause == 1]
D = pd.read_csv(f'{P}/daily_{SUF}.csv'); D = D[D.pause == 1]
PER = [('TUNE', '2026-10-30', '2026-11-17', '#e8f0fb'), ('TEST', '2026-11-17', '2026-11-26', '#fdf1e2'),
       ('NEW', '2026-11-26', '2026-12-02', '#e9f7ea'), ('2-6 Dec (partly seen)', '2026-12-02', '2026-12-07', '#eeeeee')]
NAME = {'FP': 'FP (now)', 'FPL': 'FP+LINK (all 19)', 'FPLL': 'FP+LINK-lite'}
COL = {'FP': '#1f4e9c', 'FPL': '#d9822b', 'FPLL': '#3a9a4a'}
seeds = sorted(Pk.seed.unique())
fig, axes = plt.subplots(len(seeds), 1, figsize=(14, 4.2 * len(seeds)), sharex=True, squeeze=False)
for ax, k in zip(axes[:, 0], seeds):
    t0 = Pk[Pk.seed == k].ts.min()
    for name, a, b, c in PER:
        if pd.Timestamp(b).timestamp() > t0: ax.axvspan(max(pd.Timestamp(a), pd.to_datetime(t0, unit='s').normalize()), pd.Timestamp(b), color=c, zorder=0)
    for v in ['FP', 'FPL', 'FPLL']:
        b = Pk[(Pk.model == v) & (Pk.seed == k)].sort_values('ts')
        if not len(b): continue
        nd = D[(D.model == v) & (D.seed == k)].day.nunique()
        t = pd.to_datetime(b.ts, unit='s'); c = b.pnl.cumsum().to_numpy()
        dd = (c - np.maximum.accumulate(np.concatenate([[0], c]))[1:]).min()
        ax.plot(t, c, color=COL[v], lw=2.2 if v == 'FP' else 1.4,
                label=f'{NAME[v]}: {c[-1] / nd:+.2f} SOL/day, worst drop {dd:.2f} SOL, {len(b) / nd:.0f} buys/day')
    ax.axhline(0, color='grey', lw=0.6); ax.grid(alpha=0.25)
    ax.set_title(f'seed {k}', loc='left', fontsize=11); ax.set_ylabel('SOL (0.05/buy)')
    ax.legend(fontsize=9, loc='upper left')
    ylim = ax.get_ylim()
    for name, a, b, c in PER:
        if pd.Timestamp(b).timestamp() > t0:
            ax.text(max(pd.Timestamp(a), pd.to_datetime(t0, unit='s')) + (pd.Timestamp(b) - max(pd.Timestamp(a), pd.to_datetime(t0, unit='s'))) / 2,
                    ylim[0] + 0.03 * (ylim[1] - ylim[0]), name, ha='center', fontsize=8, color='#555')
axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
fig.suptitle('SIMULATED walk-forward, live fp rule: retrained daily, buy top 2% (yesterday\'s line), +30/-20/120 s at slot 2,\n'
             'flat 0.05 SOL, max 5 open, crash pause ON. Wallet-link inputs from pump-feed recordings only (point-in-time).', fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT, dpi=105); print(OUT)
