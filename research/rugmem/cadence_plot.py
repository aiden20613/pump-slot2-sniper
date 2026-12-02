exec(open('cadence_eval.py').read().split('out = []')[0])
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
grid = np.arange(T_1H, P.ts.max() + 1, 900)
x = pd.to_datetime(grid, unit='s', utc=True).tz_convert('America/New_York').tz_localize(None)
fig, ax = plt.subplots(figsize=(12, 5.6), dpi=120); fig.patch.set_facecolor('#0A0C0F'); ax.set_facecolor('#101318')
cols = {24: '#3FB97A', 12: '#7CC4F5', 6: '#B39DDB', 3: '#F5A97F', 1: '#E0A93B'}
for K in (24, 12, 6, 3, 1):
    cur, dds = [], []
    for s, d in P[(P.K == K) & (P.ts >= T_1H)].groupby('seed'):
        c = d.sol.cumsum().to_numpy(); i = np.searchsorted(d.ts.to_numpy(), grid, side='right') - 1
        cur.append(np.where(i >= 0, c[np.clip(i, 0, None)], 0.0)); cc = d.sol.cumsum(); dds.append((cc - cc.cummax()).min())
    A = np.vstack(cur)
    ax.plot(x, A.mean(0), color=cols[K], lw=2.4 if K == 24 else 1.6, label=f'retrain every {K} h{" (live now)" if K == 24 else ""}: {A.mean(0)[-1]:+.2f} SOL · max DD {np.mean(dds):+.2f} · {len(cur)} seed{"s" if len(cur) > 1 else ""}')
ax.axvline(pd.Timestamp(T_DROP, unit='s', tz='UTC').tz_convert('America/New_York').tz_localize(None), color='#56606C', ls=':', lw=1)
ax.axhline(0, color='#39414C', lw=1, ls='--')
ax.set_title('Plain F1, retraining period test · Nov 17 – Nov 23 19:00 ET · 0.05 SOL/buy · dotted = today 14:27 ET', color='#E7E9EC', fontsize=10.5)
ax.tick_params(colors='#7D8693'); [s.set_color('#1D222A') for s in ax.spines.values()]
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d')); ax.grid(color='#161A20'); ax.set_ylabel('cumulative SOL', color='#7D8693')
ax.legend(facecolor='#12161C', edgecolor='#2A313B', labelcolor='#E7E9EC', loc='upper left', fontsize=9)
plt.tight_layout(); plt.savefig(f'{R}/cadence_pnl.png', facecolor=fig.get_facecolor()); print('ok')
