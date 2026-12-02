import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
S = '/root/.hermes/cache/scratch/rugmodel'
C = pd.read_parquet(f'{S}/cum_hourly.parquet'); G = pd.read_csv(f'{S}/grid.csv').set_index('option')
idx = pd.to_datetime(C.index, unit='s', utc=True)
LINES = [('base', 'baseline F1 (live rule)', 'black'), ('full VETO 0.3', 'rug model: skip if P(rug) >= 0.3', 'tab:red'),
         ('nowal VETO 0.3', 'rug model w/o wallet inputs: skip if >= 0.3', 'tab:orange'),
         ('full HALF 0.3', 'rug model: half size if P(rug) >= 0.3', 'tab:purple'),
         ('full VETO 0.3 + R1', 'skip >= 0.3 + no double on repeat name', 'tab:green'),
         ('R1 no-double repeat name 1h', 'no double on repeat name 1h (namecap)', 'tab:blue')]
fig, ax = plt.subplots(2, 1, figsize=(13, 9.5))
t17 = pd.Timestamp('2026-11-17', tz='UTC')
for o, lab, col in LINES:
    y = C[o].values; g = G.loc[o]
    ax[0].plot(idx, y, color=col, lw=2.2 if o == 'base' else 1.6,
               label=f"{lab}: TUNE {g['TUNE_sol_day']:+.2f}/d DD {g['TUNE_dd']:.2f} | TEST {g['TEST_sol_day']:+.2f}/d DD {g['TEST_dd']:.2f}")
    m = idx >= t17; y2 = y[m] - y[m][0]
    ax[1].plot(idx[m], y2, color=col, lw=2.2 if o == 'base' else 1.6,
               label=f"{lab}: {g['TEST_sol_day']:+.3f} SOL/day, max DD {g['TEST_dd']:.3f} (worst seed {g['TEST_dd_worst_seed']:.3f})")
for a in ax:
    a.axhline(0, color='grey', lw=0.6); a.grid(alpha=0.25); a.set_ylabel('cumulative SOL (4-seed mean)')
    a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b')); a.legend(fontsize=8, loc='upper left')
ax[0].axvspan(pd.Timestamp('2026-10-30', tz='UTC'), t17, color='tab:blue', alpha=0.05)
ax[0].axvspan(t17, idx[-1], color='tab:red', alpha=0.06)
ax[0].axvline(pd.Timestamp('2026-11-02', tz='UTC'), color='grey', ls=':', lw=1)
ax[0].text(pd.Timestamp('2026-11-02 06:00', tz='UTC'), ax[0].get_ylim()[1] * 0.93, 'rug model starts 2 Nov', fontsize=8, color='grey')
ax[0].text(pd.Timestamp('2026-11-08', tz='UTC'), ax[0].get_ylim()[1] * 0.05, 'TUNE 30 Oct-16 Nov', fontsize=9, color='tab:blue')
ax[0].text(pd.Timestamp('2026-11-19', tz='UTC'), ax[0].get_ylim()[1] * 0.05, 'TEST 17-26 Nov', fontsize=9, color='tab:red')
ax[0].set_title('SIMULATED (walk-forward backtest): F1 picks, live tier sizes 0.021/0.0425/0.085 SOL, 4 seeds, 30 Oct-26 Nov')
ax[1].set_title('TEST only (17-26 Nov), from 0 at 17 Nov 00:00 UTC')
ax[1].xaxis.set_major_locator(mdates.DayLocator())
plt.tight_layout(); plt.savefig(f'{S}/../clf/pnl_rugmodel.png', dpi=110)
print('saved')
