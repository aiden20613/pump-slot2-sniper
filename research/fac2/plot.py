"""Chart: cumulative SOL (SIMULATED, purple rule) OFF vs best variants, 4-seed mean; underwater (drop from peak) per seed mean; NEW zoom.
    /root/.hermes/venvs/img/bin/python plot.py TAG 'rule1;rule2;...'"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
R = '/root/aiden-bot/research/fac2'; TAG = sys.argv[1]; RULES = sys.argv[2].split(';')
C = pd.read_parquet(f'{R}/curves_{TAG}.parquet'); G = pd.read_csv(f'{R}/runs_{TAG}.csv')
LBL = {'OFF (purple, no veto)': 'no detector (OFF)', 'OLD 0.3': 'old detector, skip if P>=0.3 (was live)', 'OLD 0.2': 'old detector, P>=0.2',
       'N1 0.2': 'new label, skip if P>=0.2', 'N2 0.2': 'new label + creator history, P>=0.2', 'N1 0.3': 'new label, P>=0.3', 'N2 0.3': 'new label + creator history, P>=0.3'}
COL = ['#444444', '#d62728', '#ff7f0e', '#1f77b4', '#2ca02c', '#9467bd']
grid = pd.date_range('2026-10-30', '2026-12-02', freq='10min', tz='UTC')
fig, ax = plt.subplots(3, 1, figsize=(13, 12), gridspec_kw=dict(height_ratios=[3, 1.4, 2.2]))
for i, rn in enumerate(RULES):
    cs, uw, cz = [], [], []
    for s, c in C[C.rule == rn].groupby('seed'):
        c = c.sort_values('ts'); t = pd.to_datetime(c.ts, unit='s', utc=True)
        cum = pd.Series(c.sol.cumsum().to_numpy(), index=t); cum = cum[~cum.index.duplicated(keep='last')].reindex(grid, method='ffill').fillna(0)
        cs.append(cum); uw.append(cum - np.maximum.accumulate(np.maximum(cum, 0)))
        z = c[c.day >= '2026-11-26']; zt = pd.to_datetime(z.ts, unit='s', utc=True)
        zc = pd.Series(z.sol.cumsum().to_numpy(), index=zt); zc = zc[~zc.index.duplicated(keep='last')]
        cz.append(zc.reindex(grid[grid >= pd.Timestamp('2026-11-26', tz='UTC')], method='ffill').fillna(0))
    g = G[G.rule == rn].groupby('per')[['sol', 'dd']].mean()
    lab = (f"{LBL.get(rn, rn)}: TUNE {g.loc['TUNE', 'sol']:+.2f}/d DD {g.loc['TUNE', 'dd']:.2f} | TEST {g.loc['TEST', 'sol']:+.2f}/d DD {g.loc['TEST', 'dd']:.2f}"
           f" | NEW {g.loc['NEW', 'sol']:+.2f}/d DD {g.loc['NEW', 'dd']:.2f}")
    lw = 2.4 if i == 0 else 1.6
    ax[0].plot(grid, pd.concat(cs, axis=1).mean(axis=1), color=COL[i], lw=lw, label=lab)
    ax[1].plot(grid, pd.concat(uw, axis=1).mean(axis=1), color=COL[i], lw=1.3)
    gz = G[(G.rule == rn) & (G.per == 'NEW')]
    ax[2].plot(cz[0].index, pd.concat(cz, axis=1).mean(axis=1), color=COL[i], lw=lw,
               label=f"{LBL.get(rn, rn)}: {gz.sol.mean():+.2f} SOL/day, max DD per seed {', '.join(f'{x:.2f}' for x in gz.sort_values('seed').dd)}")
for a in ax[:2]:
    for (a0, a1, nm, col) in (('2026-10-30', '2026-11-17', 'TUNE', '#eeeeee'), ('2026-11-17', '2026-11-26', 'TEST', '#e6f0ff'), ('2026-11-26', '2026-12-02', 'NEW', '#fff2df')):
        a.axvspan(pd.Timestamp(a0, tz='UTC'), pd.Timestamp(a1, tz='UTC'), color=col, zorder=0)
        if a is ax[0]: a.text(pd.Timestamp(a0, tz='UTC') + pd.Timedelta(hours=8), 0.97, nm, transform=a.get_xaxis_transform(), va='top', fontsize=10, color='#555')
    a.xaxis.set_major_locator(mdates.DayLocator(interval=2)); a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax[0].set_title('SIMULATED - live rule "purple" (F1 tiers + 2nd buy when fp agrees), factory-detector skip on both buys; 4-seed mean, cumulative SOL', fontsize=11)
ax[0].set_ylabel('cumulative SOL'); ax[0].legend(fontsize=8, loc='lower right'); ax[0].grid(alpha=.3)
ax[1].set_ylabel('drop from peak (SOL)\nmean of 4 seeds'); ax[1].grid(alpha=.3)
ax[2].set_title('NEW period zoom 26 Nov - 1 Dec (cumulative from 26 Nov, 4-seed mean)', fontsize=10)
ax[2].xaxis.set_major_locator(mdates.DayLocator()); ax[2].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax[2].legend(fontsize=8, loc='upper left'); ax[2].grid(alpha=.3); ax[2].set_ylabel('SOL since 26 Nov')
plt.tight_layout(); out = f'{R}/pnl_fac2.png'; plt.savefig(out, dpi=110); print(out)
