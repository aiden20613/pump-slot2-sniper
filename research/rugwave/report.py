"""Report: TUNE-picked family winners, sorted grid with SOL/DD ratio, per-day 20-25 Nov, crash-day recovery,
F1M market-input importance, chart. Run after eval.py."""
import glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
O = '/root/.hermes/cache/scratch/rugwave'; R = '/root/aiden-bot/research/rugwave'
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 400)
G = pd.read_csv(f'{O}/grid.csv')
for p in ('TEST', 'TUNE'): G[f'{p}_sol_per_dd'] = G[f'{p}_sol_day'] / -G[f'{p}_dd']
G = G.sort_values(['sizing', 'TEST_dd', 'TEST_sol_day'], ascending=[True, False, False])
G.to_csv(f'{O}/grid_sorted.csv', index=False)
fam = lambda r: ('F1M' if r.model == 'F1M' else 'F1') + '|' + ('bar' if r.weather.startswith('bar') else 'half' if r.weather.startswith('half') else '-') \
    + '|' + ('any' if r.burst.startswith('any') else 'own' if r.burst.startswith('own') else '-')
G['family'] = G.apply(fam, axis=1)
T = G[G.sizing == 'tiers']
# TUNE pick per family: best TUNE max DD, then TUNE SOL/day
win = T.sort_values(['TUNE_dd', 'TUNE_sol_day'], ascending=[False, False]).groupby('family').head(1)
print('== family winners picked on TUNE (tiers sizing), shown with TEST')
c = ['option', 'TUNE_sol_day', 'TUNE_dd', 'TUNE_sol_per_dd', 'TEST_sol_day', 'TEST_dd', 'TEST_dd_worst_seed', 'TEST_worst_day',
     'TEST_buys_day', 'TEST_rug_share', 'TEST_sol_per_dd']
print(win.sort_values(['TEST_dd', 'TEST_sol_day'], ascending=False)[c].round(3).to_string(index=False))
win.to_csv(f'{O}/tune_winners.csv', index=False)
for sz in ('flat', 'tiers'):
    print(f'\n== grid {sz}, top 25 by TEST DD then SOL/day')
    print(G[G.sizing == sz][c + ['TUNE_buys_day']].head(25).round(3).to_string(index=False))
    print(f'-- {sz}: F1 baseline + single-family rows')
    sel = G[(G.sizing == sz) & ((G.burst == 'none') | (G.weather == 'none'))]
    print(sel[c].round(3).to_string(index=False))
# per day
D = pd.read_csv(f'{O}/per_day.csv')
CD = pd.read_csv(f'{O}/crash_days.csv').set_index('day')
import os
show = os.environ['SHOW'].split(',') if os.environ.get('SHOW') else ['F1'] + [o for o in win.option if o != 'F1']
print('\n== per day 20-25 Nov (tiers, 4-seed mean): day SOL | intraday DD | buys | rug share')
for o in show:
    x = D[(D.option == o) & (D.sizing == 'tiers')].set_index('day')
    print(f'{o:28s} ' + '  '.join(f'{d[5:]} {r.sol:+.3f}|{r.dd:.3f}|{r.buys:.0f}|{r.rug_share*100:.0f}%' for d, r in x.iterrows()))
# crash days: 23 Nov + test days with >= 7 crash30 >= 0.054 hours
crash = sorted(set(['2026-11-23'] + [d for d, r in CD.iterrows() if d >= '2026-11-17' and r.hours_ge054 >= 7]))
print('\n== crash days', crash, CD.loc[crash, 'hours_ge054'].to_dict())
rows = []
for sz in ('flat', 'tiers'):
    b = D[(D.option == 'F1') & (D.sizing == sz)].set_index('day')
    for o in D.option.unique():
        x = D[(D.option == o) & (D.sizing == sz)].set_index('day')
        for d in crash:
            if d not in x.index: continue
            rows.append(dict(option=o, sizing=sz, day=d, base_sol=b.loc[d, 'sol'], sol=x.loc[d, 'sol'], base_dd=b.loc[d, 'dd'], dd=x.loc[d, 'dd'],
                             dd_removed=1 - x.loc[d, 'dd'] / b.loc[d, 'dd'] if b.loc[d, 'dd'] < 0 else np.nan))
C = pd.DataFrame(rows); C.to_csv(f'{O}/crash.csv', index=False)
Cs = C.groupby(['option', 'sizing']).agg(base_sol=('base_sol', 'sum'), sol=('sol', 'sum'), dd_removed_mean=('dd_removed', 'mean')).reset_index()
Cs.to_csv(f'{O}/crash_summary.csv', index=False)
print('crash days total SOL (sum over crash days) and mean share of the intraday drop removed; tiers, family winners')
print(Cs[(Cs.sizing == 'tiers') & Cs.option.isin(show)].round(3).to_string(index=False))
for o in show:
    x = C[(C.option == o) & (C.sizing == 'tiers')]
    print(f'  {o:28s} ' + '  '.join(f'{r.day[5:]}: SOL {r.base_sol:+.3f}->{r.sol:+.3f}, DD {r.base_dd:.3f}->{r.dd:.3f}' for r in x.itertuples()))
# importance (F1M)
I = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{R}/imp/F1M_*.parquet')])
Im = I.groupby('feat').gain.mean().sort_values(ascending=False)
rank = {f: i + 1 for i, f in enumerate(Im.index)}
mk = [f for f in Im.index if f.startswith('mk_')]
print(f'\n== F1M importance (gain share, mean over {I.groupby(["seed","day"]).ngroups} models; rank of {len(Im)})')
print('  ' + ', '.join(f'{f} {Im[f]*100:.2f}% (#{rank[f]})' for f in mk), f'| all 8 together {Im[mk].sum()*100:.1f}%')
print('  top 5 overall: ' + ', '.join(f'{f} {Im[f]*100:.1f}%' for f in Im.index[:5]))
Im.to_csv(f'{O}/importance_F1M.csv')
# chart: cumulative SOL, tiers sizing, 4-seed mean
CU = pd.read_parquet(f'{O}/cum_tiers.parquet')
t = pd.to_datetime(CU.index, unit='s', utc=True)
fig, ax = plt.subplots(figsize=(13, 6.5))
for o in show[:7]:
    r = T[T.option == o].iloc[0]
    lab = o + (f'  (TEST {r.TEST_sol_day:+.2f}/day, DD {r.TEST_dd:.2f})' if r is not None else '')
    ax.plot(t, CU[o].values, lw=2.4 if o == 'F1' else 1.5, color='k' if o == 'F1' else None, label=lab)
ax.axvline(pd.Timestamp('2026-11-17', tz='UTC'), color='grey', ls='--'); ax.text(pd.Timestamp('2026-11-17 02:00', tz='UTC'), ax.get_ylim()[0] * 0.9 + ax.get_ylim()[1] * 0.1, 'TEST ->', color='grey')
for d in crash:
    ax.axvspan(pd.Timestamp(d, tz='UTC'), pd.Timestamp(d, tz='UTC') + pd.Timedelta('1D'), color='red', alpha=0.06)
ax.set_title('Rug-wave options, cumulative SOL, live score tiers (0.0425 x 0.5/1/1/1/2), 4-seed mean, walk-forward 30 Oct-25 Nov (red = crash days)')
ax.set_ylabel('SOL'); ax.grid(alpha=.3); ax.legend(loc='upper left', fontsize=9)
fig.tight_layout(); fig.savefig('/root/.hermes/cache/scratch/clf/pnl_rugwave.png', dpi=110)
print('chart written')
