# Rug memory C10 vs today's rule: cumulative SOL, mean of 4 seeds with min..max band (0.05 SOL per buy), ET axis.
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
P = pd.read_parquet('/root/aiden-bot/research/rugmem/picks_all.parquet')
P['sol'] = 0.05 * (P.ret + 0.006) - 0.0006
grid = pd.date_range(pd.to_datetime(P.ts.min(), unit='s'), pd.to_datetime(P.ts.max(), unit='s'), freq='1h')
opts = [('base', 'Now: fp, no rug rule', '#7D8693'), ('base +pause', 'Now + weather pause', '#E0A93B'), ('base+C10', 'Rug memory C10', '#3FB97A')]
fig, ax = plt.subplots(figsize=(12, 5.6), dpi=120)
fig.patch.set_facecolor('#0A0C0F'); ax.set_facecolor('#101318')
for opt, lab, col in opts:
    curves = []
    for s, d in P[P.option == opt].groupby('seed'):
        d = d.sort_values('ts'); c = d.sol.cumsum().to_numpy(); t = pd.to_datetime(d.ts, unit='s').to_numpy()
        i = np.searchsorted(t, grid.to_numpy(), side='right') - 1
        curves.append(np.where(i >= 0, c[np.clip(i, 0, None)], 0.0))
    A = np.vstack(curves); m = A.mean(0)
    x = grid.tz_localize('UTC').tz_convert('America/New_York').tz_localize(None)
    pk = np.maximum.accumulate(m); dd = (m - pk).min()
    ax.fill_between(x, A.min(0), A.max(0), color=col, alpha=.15, lw=0)
    ax.plot(x, m, color=col, lw=2.2 if 'C10' in opt else 1.6, label=f'{lab}: {m[-1]:+.2f} SOL · max DD {dd:+.2f}')
ax.axhline(0, color='#39414C', lw=1, ls='--')
ax.set_title('Rug memory C10 vs now · backtest Oct 30 – Nov 22 (ET) · 0.05 SOL per buy · mean of 4 seeds (band = seed range)', color='#E7E9EC', fontsize=10.5)
ax.tick_params(colors='#7D8693'); [s.set_color('#1D222A') for s in ax.spines.values()]
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d')); ax.set_ylabel('cumulative SOL', color='#7D8693'); ax.grid(color='#161A20')
ax.legend(facecolor='#12161C', edgecolor='#2A313B', labelcolor='#E7E9EC', loc='upper left')
out = '/root/aiden-bot/research/rugmem/c10_pnl.png'
plt.tight_layout(); plt.savefig(out, facecolor=fig.get_facecolor()); print(out)
