"""link_all charts (img venv):
  pnl_v1f_link.png   : V1F vs +LINK vs +LITE vs FIX25+LINK (and FIX25), per seed: cumulative SOL (left) + drawdown (right)
  pnl_models_link.png: each paper model (crash pause ON): baseline vs its best link variant, mean of seeds per buy-time + seed range
usage: SUF=final python plot.py"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
P = '/root/aiden-bot/research/link_all'; SUF = os.environ.get('SUF', 'final')
PER = [('TUNE', '2026-10-30', '2026-11-17', '#e8f0fb'), ('TEST', '2026-11-17', '2026-11-26', '#fdf1e2'),
       ('NEW', '2026-11-26', '2026-12-02', '#e9f7ea'), ('2-6 Dec*', '2026-12-02', '2026-12-07', '#eeeeee')]
def bands(ax, lab=True):
    for name, a, b, c in PER:
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=c, zorder=0)
    if lab:
        y0, y1 = ax.get_ylim()
        for name, a, b, c in PER:
            ax.text(pd.Timestamp(a) + (pd.Timestamp(b) - pd.Timestamp(a)) / 2, y0 + 0.03 * (y1 - y0), name, ha='center', fontsize=7, color='#555')
def curve(b):
    b = b.sort_values('ts'); t = pd.to_datetime(b.ts, unit='s'); c = b.sol.cumsum().to_numpy()
    u = c - np.maximum.accumulate(np.maximum(c, 0)); return t, c, u

if os.path.exists(f'{P}/picks_v1f_{SUF}.parquet'):
    Pk = pd.read_parquet(f'{P}/picks_v1f_{SUF}.parquet')
    V = [('BASE', 'V1F (live now)', '#1f4e9c', 2.2), ('L', 'V1F+LINK (all 19)', '#d9822b', 1.3), ('LL', 'V1F+LITE (4)', '#3a9a4a', 1.3),
         ('L@25', 'fixed 0.025 + LINK', '#b0248a', 1.3), ('BASE@25', 'fixed 0.025 alone', '#888888', 1.0)]
    seeds = sorted(Pk.seed.unique())
    fig, axes = plt.subplots(len(seeds), 2, figsize=(17, 3.9 * len(seeds)), squeeze=False, gridspec_kw={'width_ratios': [2.2, 1]})
    for r, k in enumerate(seeds):
        ax, au = axes[r]
        for v, nm, col, lw in V:
            b = Pk[(Pk['var'] == v) & (Pk.seed == k)]
            if not len(b): continue
            t, c, u = curve(b); nd = b.tday.nunique()
            ax.plot(t, c, color=col, lw=lw, ls='--' if v == 'BASE@25' else '-', label=f'{nm}: {c[-1]:+.1f} SOL total, worst drop {u.min():.2f}')
            au.plot(t, u, color=col, lw=lw * 0.8, ls='--' if v == 'BASE@25' else '-')
        ax.axhline(0, color='grey', lw=0.6); ax.grid(alpha=0.25); ax.legend(fontsize=8, loc='upper left')
        ax.set_title(f'seed {k}: cumulative SOL', loc='left', fontsize=10); ax.set_ylabel('SOL')
        au.set_title(f'seed {k}: drop from previous high (SOL)', loc='left', fontsize=10); au.grid(alpha=0.25)
        bands(ax); bands(au, False)
        for a in (ax, au): a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    fig.suptitle('V1F + wallet-link inputs - SIMULATED walk-forward with the live V1F rule (retrained nightly, buy >= yesterday\'s q98 line or fixed 0.025,\n'
                 'size 0.0425 x [.5,1,1,1,2] by margin, max 5 open, +30/-20/120 s at slot 2, no crash pause). *2-6 Dec partly seen.', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{P}/pnl_v1f_link.png', dpi=100); print(f'{P}/pnl_v1f_link.png')

if os.path.exists(f'{P}/picks_paper_{SUF}.parquet') and os.path.exists(f'{P}/best_{SUF}.csv'):
    Pk = pd.read_parquet(f'{P}/picks_paper_{SUF}.parquet'); Pk = Pk[Pk.pause == 1]
    best = pd.read_csv(f'{P}/best_{SUF}.csv').set_index('model')
    ms = [m for m in ['copy', 'ens', 'template', 'shape', 'base'] if m in best.index]
    fig, axes = plt.subplots(len(ms), 1, figsize=(14, 3.4 * len(ms)), squeeze=False, sharex=True)
    grid = pd.date_range('2026-10-30', '2026-12-07', freq='1h')
    for ax, m in zip(axes[:, 0], ms):
        for v, col, lab in [(m, '#1f4e9c', f'{m} (baseline)'), (best.loc[m, 'var'], '#d9822b', best.loc[m, 'label'])]:
            Ys = []
            for k in sorted(Pk[Pk['var'] == v].seed.unique()):
                b = Pk[(Pk['var'] == v) & (Pk.seed == k)].sort_values('ts')
                s = pd.Series(b.sol.cumsum().to_numpy(), index=pd.to_datetime(b.ts, unit='s'))
                Ys.append(s[~s.index.duplicated(keep='last')].reindex(grid, method='ffill').fillna(0).to_numpy())
            if not Ys: continue
            Y = np.vstack(Ys); mu = Y.mean(0)
            ax.fill_between(grid, Y.min(0), Y.max(0), color=col, alpha=0.15)
            dd = (mu - np.maximum.accumulate(np.maximum(mu, 0))).min()
            ax.plot(grid, mu, color=col, lw=1.8, label=f'{lab}: {mu[-1]:+.1f} SOL (mean of {len(Ys)} seeds), mean-curve worst drop {dd:.2f}')
        ax.axhline(0, color='grey', lw=0.6); ax.grid(alpha=0.25); ax.legend(fontsize=8, loc='upper left')
        ax.set_title(f'{m}: {best.loc[m, "verdict"]}', loc='left', fontsize=10); ax.set_ylabel('SOL (0.05/buy)'); bands(ax)
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    fig.suptitle('Paper models + wallet-link inputs - SIMULATED walk-forward, paper1 rule (nightly retrain, top 2% / ens top 1% by yesterday\'s line,\n'
                 'flat 0.05 SOL, max 5 open, crash pause ON). Line = mean of seeds, band = seed range. *2-6 Dec partly seen.', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f'{P}/pnl_models_link.png', dpi=100); print(f'{P}/pnl_models_link.png')
