# Chart: backtest vs real live, Nov 21-22 CST (cumulative SOL)
import json, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
P = pd.read_parquet('/root/aiden-bot/research/rugmem/picks_all.parquet')
B = P[(P.option == 'base') & (P.seed == 1)].copy()
B['d'] = pd.to_datetime(B.ts - 6 * 3600, unit='s').dt.strftime('%m-%d')
B = B[B.d.isin(['11-21', '11-22'])].sort_values('ts')
live = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t.get('state') == 'closed' and t.get('net_sol') is not None:
        live[t['mint']] = t
L = pd.DataFrame([dict(ts=t['t0'], net=t['net_sol'], ret=t['ret'], g=(t['sale']['proceeds_sol'] / t['fill']['cost_sol'] - 1) if (t.get('sale') or {}).get('proceeds_sol') is not None and (t.get('fill') or {}).get('cost_sol') else t['ret']) for t in live.values()])
L['d'] = pd.to_datetime(L.ts - 6 * 3600, unit='s').dt.strftime('%m-%d')
L = L[L.d.isin(['11-21', '11-22'])].sort_values('ts')
sol = lambda r: 0.05 * (r + 0.006) - 0.0006
tcut = B.ts.max()
L2 = L[L.ts <= tcut]
sh = B[B.mint.isin(live)]
ser = [('backtest (all its buys, 0.05 SOL)', B.ts, sol(B.ret).cumsum(), '#7CC4F5'),
       ('backtest, only coins live bought', sh.ts, sol(sh.ret).cumsum(), '#F5A97F'),
       ('live prices at a flat 0.05 SOL (same costs)', L2.ts, (0.05 * L2.g - 0.0006).cumsum(), '#B39DDB'),
       ('live REAL SOL (real sizes)', L2.ts, L2.net.cumsum(), '#3FB97A')]
fig, ax = plt.subplots(figsize=(11, 5.2), dpi=120)
fig.patch.set_facecolor('#0A0C0F'); ax.set_facecolor('#101318')
for lab, x, y, c in ser:
    xs = pd.to_datetime(x - 6 * 3600, unit='s')
    ax.step(xs, y, where='post', color=c, lw=2, label=f'{lab}: {y.iloc[-1]:+.3f}')
ax.axhline(0, color='#39414C', lw=1, ls='--')
ax.set_title('Backtest vs the real live bot · Nov 21–22 CST (until the last exported launch)', color='#E7E9EC')
ax.tick_params(colors='#7D8693'); [s.set_color('#1D222A') for s in ax.spines.values()]
ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M')); ax.set_ylabel('SOL', color='#7D8693')
ax.grid(color='#161A20'); leg = ax.legend(facecolor='#12161C', edgecolor='#2A313B', labelcolor='#E7E9EC', loc='upper left')
out = '/root/aiden-bot/research/rugmem/bt_vs_live.png'
plt.tight_layout(); plt.savefig(out, facecolor=fig.get_facecolor()); print(out)
