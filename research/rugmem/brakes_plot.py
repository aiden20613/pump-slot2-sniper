# cumulative SOL (Oct 30 - Nov 23 19:00 ET), mean of 4 seeds, for the main brake options
exec(open('brakes.py').read().split('BRAKES = [')[0])
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
sets = [('base', None, 0, 0, 0, 'fp, no rule (before today)', '#7D8693'), ('base+C10', None, 0, 0, 0, 'fp + C10 (live now)', '#3FB97A'),
        ('base+C10', 'own', 3, 5, 30, 'fp + C10 + brake 3 of 5 → 30 min', '#E0A93B'), ('F1', None, 0, 0, 0, 'F1', '#7CC4F5'),
        ('F1+C10', 'own', 2, 3, 15, 'F1 + C10 + brake 2 of 3 → 15 min', '#F5A97F')]
grid = np.arange(P.ts.min(), P.ts.max() + 1, 1800)
x = pd.to_datetime(grid, unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
fig, ax = plt.subplots(figsize=(12, 5.6), dpi=120); fig.patch.set_facecolor('#0A0C0F'); ax.set_facecolor('#101318')
for opt, kind, a, b, w, lab, col in sets:
    cur = []; dds = []
    for s, d in P[P.option == opt].sort_values('ts').groupby('seed'):
        k = d[brake(d, kind, a, b, w)] if kind else d
        c = k.sol.cumsum().to_numpy(); i = np.searchsorted(k.ts.to_numpy(), grid, side='right') - 1
        cur.append(np.where(i >= 0, c[np.clip(i, 0, None)], 0.0)); cc = k.sol.cumsum(); dds.append((cc - cc.cummax()).min())
    A = np.vstack(cur)
    ax.fill_between(x, A.min(0), A.max(0), color=col, alpha=.12, lw=0)
    ax.plot(x, A.mean(0), color=col, lw=2, label=f'{lab}: {A.mean(0)[-1]:+.1f} SOL · max DD {np.mean(dds):+.2f}')
ax.axhline(0, color='#39414C', lw=1, ls='--')
ax.set_title('Brakes on top of C10 · backtest Oct 30 – Nov 23 19:00 ET (incl. today\'s crash) · 0.05 SOL/buy · 4 seeds', color='#E7E9EC', fontsize=10.5)
ax.tick_params(colors='#7D8693'); [s.set_color('#1D222A') for s in ax.spines.values()]
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d')); ax.grid(color='#161A20'); ax.set_ylabel('cumulative SOL', color='#7D8693')
ax.legend(facecolor='#12161C', edgecolor='#2A313B', labelcolor='#E7E9EC', loc='upper left', fontsize=9)
plt.tight_layout(); plt.savefig(f'{R}/brakes_pnl.png', facecolor=fig.get_facecolor()); print('ok')
