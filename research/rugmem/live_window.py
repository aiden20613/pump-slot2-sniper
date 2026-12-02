# Options over the live bot's trading time only (first real live trade .. end of the exported data), 0.05 SOL/buy,
# mean of 4 seeds (band = seed range), plus the real live bot on the same window (real sizes and at a flat 0.05).
import json, glob, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
P = pd.read_parquet('/root/aiden-bot/research/rugmem/picks_all.parquet')
P['sol'] = 0.05 * (P.ret + 0.006) - 0.0006
recs = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe'): recs[t.get('id') or t['mint']] = t
L = pd.DataFrame([dict(ts=t['t0'], net=t['net_sol'], g=(t['sale']['proceeds_sol'] / t['fill']['cost_sol'] - 1))
                  for t in recs.values() if t.get('state') == 'closed' and t.get('net_sol') is not None
                  and (t.get('sale') or {}).get('proceeds_sol') is not None and (t.get('fill') or {}).get('cost_sol')]).sort_values('ts')
import os
t1 = pd.read_parquet(sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))[-1], columns=['ts']).ts.max()
t0 = float(os.environ.get('T0', 0)) or L.ts.min()
P = P[(P.ts >= t0) & (P.ts <= t1)]; L = L[(L.ts >= t0) & (L.ts <= t1)]
ET = lambda s: pd.to_datetime(pd.Series(s).to_numpy(), unit='s', utc=True).tz_convert('America/New_York').to_series().reset_index(drop=True)
print(f'window {ET(pd.Series([t0])).iloc[0]:%b %d %H:%M} .. {ET(pd.Series([t1])).iloc[0]:%b %d %H:%M} ET ({(t1-t0)/3600:.1f} h)')
grid = np.arange(t0, t1 + 1, 600)
opts = [('base', 'fp (live model) · no rule', '#7D8693'), ('base+C10', 'fp + C10 (live now)', '#3FB97A'), ('F1', 'F1 model', '#7CC4F5'), ('F1+C10', 'F1 + C10', '#B39DDB')]
fig, ax = plt.subplots(figsize=(12, 5.6), dpi=120)
fig.patch.set_facecolor('#0A0C0F'); ax.set_facecolor('#101318')
x = ET(pd.Series(grid)).dt.tz_localize(None)
rows = []
for opt, lab, col in opts:
    cur, per = [], []
    for s, d in P[P.option == opt].groupby('seed'):
        d = d.sort_values('ts'); c = d.sol.cumsum().to_numpy(); i = np.searchsorted(d.ts.to_numpy(), grid, side='right') - 1
        cur.append(np.where(i >= 0, c[np.clip(i, 0, None)], 0.0))
        cc = d.sol.cumsum(); per.append((len(d), d.sol.sum(), (cc - cc.cummax()).min(), (d.ret < -0.4).mean()))
    A = np.vstack(cur); m = A.mean(0); pr = np.array(per)
    rows.append((lab, pr[:, 0].mean(), pr[:, 1].mean(), pr[:, 1].min(), pr[:, 1].max(), pr[:, 2].mean(), pr[:, 2].min(), pr[:, 3].mean()))
    ax.fill_between(x, A.min(0), A.max(0), color=col, alpha=.13, lw=0)
    ax.plot(x, m, color=col, lw=2, label=f'{lab}: {pr[:,1].mean():+.2f} SOL · DD {pr[:,2].mean():+.2f}')
lx = ET(L.ts).dt.tz_localize(None)
cl = (0.05 * L.g - 0.0006).cumsum(); cr = L.net.cumsum()
ax.step(lx, cl, where='post', color='#E7E9EC', lw=1.4, ls='--', label=f'live bot, its fills at 0.05: {cl.iloc[-1]:+.2f} SOL')
ax.step(lx, cr, where='post', color='#E5544B', lw=1.6, label=f'live bot, real SOL (sizes 0.02–0.1): {cr.iloc[-1]:+.2f} SOL')
ax.axhline(0, color='#39414C', lw=1, ls='--')
ax.set_title(os.environ.get('TITLE', "Backtest options on the live bot's trading window (ET)") + ' · 0.05 SOL/buy · mean of 4 seeds', color='#E7E9EC')
ax.tick_params(colors='#7D8693'); [s.set_color('#1D222A') for s in ax.spines.values()]
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d %H:%M')); ax.grid(color='#161A20'); ax.set_ylabel('SOL', color='#7D8693')
ax.legend(facecolor='#12161C', edgecolor='#2A313B', labelcolor='#E7E9EC', loc='upper left', fontsize=9)
out = os.environ.get('OUT', '/root/aiden-bot/research/rugmem/live_window_options.png')
plt.tight_layout(); plt.savefig(out, facecolor=fig.get_facecolor()); print(out)
print(f"{'option':28s} buys  SOL (seed min..max)        maxDD (worst seed) rug share")
for r in rows: print(f'{r[0]:28s} {r[1]:5.0f} {r[2]:+.3f} ({r[3]:+.3f}..{r[4]:+.3f})  {r[5]:+.3f} ({r[6]:+.3f})  {r[7]*100:.0f}%')
print(f'live: {len(L)} trades, fills at 0.05 {cl.iloc[-1]:+.3f}, real {cr.iloc[-1]:+.3f}, DD real {(cr - cr.cummax()).min():+.3f}')
