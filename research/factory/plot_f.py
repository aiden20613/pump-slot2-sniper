"""Chart: cumulative SOL (4-seed mean, live rule, SIMULATED) F1 vs chosen factory options. usage: plot_f.py OUT.png "opt1" "opt2" ..."""
import sys, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
O = '/root/aiden-bot/research/factory'
C = pd.read_parquet(f'{O}/curves.parquet'); S = pd.read_csv(f'{O}/summary.csv').set_index('option')
out = sys.argv[1]; opts = ['F1 (live)'] + sys.argv[2:]
idx = pd.to_datetime(C.index, unit='s', utc=True)
fig, ax = plt.subplots(2, 1, figsize=(13, 9), gridspec_kw={'height_ratios': [3, 2]})
cols = ['black', 'tab:blue', 'tab:green', 'tab:orange', 'tab:red']
for k, o in enumerate(opts):
    r = S.loc[o]
    lab = (f"{o}: TEST {r.TEST_sol:+.2f}/d DD {r.TEST_dd:+.2f} | TUNE {r.TUNE_sol:+.2f}/d DD {r.TUNE_dd:+.2f} | NEW {r.NEW_sol:+.2f}/d DD {r.NEW_dd:+.2f}")
    ax[0].plot(idx, C[o].values, color=cols[k], lw=2 if k == 0 else 1.6, label=lab)
    t0 = pd.Timestamp('2026-11-13', tz='UTC'); m = idx >= t0
    v = C[o].values[m] - C[o].values[np.argmax(m)]; uw = v - np.maximum.accumulate(np.maximum(v, 0))
    ax[1].plot(idx[m], uw, color=cols[k], lw=2 if k == 0 else 1.6,
               label=f"{o}: TEST2 {r.TEST2_sol:+.2f}/d DD {r.TEST2_dd:+.2f} | 28 Nov {r.D28_sol:+.2f} DD {r.D28_dd:+.2f}")
for a in ax:
    for (s, e, c, t) in (('2026-10-30', '2026-11-17', '#eeeeee', 'TUNE'), ('2026-11-17', '2026-11-26', '#ddeeff', 'TEST'), ('2026-11-26', '2026-11-29', '#ffe9cc', 'NEW')):
        a.axvspan(pd.Timestamp(s, tz='UTC'), pd.Timestamp(e, tz='UTC'), color=c, zorder=0)
    a.axhline(0, color='grey', lw=0.6); a.legend(fontsize=7.5, loc='upper left'); a.grid(alpha=0.25)
    a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax[0].xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax[1].xaxis.set_major_locator(mdates.DayLocator(interval=1))
ax[1].axvspan(pd.Timestamp('2026-11-13', tz='UTC'), pd.Timestamp('2026-11-21', tz='UTC'), color='#f3f3f3', zorder=0)
ax[0].set_title('SIMULATED: F1 live rule vs factory-detector options, cumulative SOL (4-seed mean, 0.0425 base size, tiers, max 5 open)\nshading: TUNE 30 Oct-16 Nov | TEST 17-25 | NEW 26-28 Nov (28 Nov unseen)', fontsize=10)
ax[1].set_title('Drawdown from peak since 13 Nov (4-seed mean curve; TUNE2 13-20 grey | TEST2 21-28); table DDs = mean of per-seed DDs', fontsize=9.5)
ax[1].set_xlim(pd.Timestamp('2026-11-13', tz='UTC'), pd.Timestamp('2026-11-29 01:00', tz='UTC')); ax[1].legend(fontsize=7.5, loc='lower center', ncol=2); ax[1].set_ylim(-0.72, 0.03)
ax[0].set_ylabel('SOL'); ax[1].set_ylabel('SOL below peak')
plt.tight_layout(); plt.savefig(out, dpi=110); print(out)
