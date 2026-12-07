"""Chart: cumulative SOL (mean over seeds, hourly) R0F (live now) vs chosen rules. SIMULATED.
usage: python plot.py TAG OUT.png "rule1|rule2|rule3"   (run with /root/.hermes/venvs/img/bin/python)"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/root/aiden-bot/research/stackfp'; TAG, OUT, RS = sys.argv[1], sys.argv[2], sys.argv[3].split('|')
C = pd.read_parquet(f'{R}/curves_{TAG}.parquet'); S = pd.read_csv(f'{R}/summary_{TAG}.csv').set_index('rule')
REF = 'R0F F1 alone +FAC'; rules = [REF] + [r for r in RS if r != REF]
t0 = pd.Timestamp('2026-10-30', tz='UTC'); t1 = pd.Timestamp('2026-11-30', tz='UTC')
H = pd.date_range(t0, t1, freq='1h')
fig, (ax, ax2) = plt.subplots(2, 1, figsize=(13, 9), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
cols = ['black', '#d62728', '#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e']
ns = C.seed.nunique()
for i, r in enumerate(rules):
    K = C[C.rule == r].copy(); K['t'] = pd.to_datetime(K.ts, unit='s', utc=True).dt.floor('1h')
    cs = K.groupby(['seed', 't']).sol.sum().unstack(0).reindex(H).fillna(0).cumsum()
    m = cs.mean(axis=1); uw = (cs - cs.cummax().clip(lower=0)).mean(axis=1)
    ax2.plot(uw.index, uw.values, color=cols[i % len(cols)], lw=2.0 if r == REF else 1.3)
    s = S.loc[r]
    lab = (f"{r.replace(' +FAC', ' + factory veto')}: TUNE {s.TUNE_sol:+.2f}/d DD {s.TUNE_dd:+.2f} | TEST {s.TEST_sol:+.2f}/d DD {s.TEST_dd:+.2f} "
           f"(worst seed {s.TEST_ddw:+.2f}) | NEW {s.NEW_sol:+.2f}/d")
    ax.plot(m.index, m.values, color=cols[i % len(cols)], lw=2.4 if r == REF else 1.6, label=lab)
for a_ in (ax, ax2):
  for a, b, n, c in (('2026-10-30', '2026-11-17', 'TUNE', '#f2f2f2'), ('2026-11-17', '2026-11-26', 'TEST', '#e6f0ff'), ('2026-11-26', '2026-11-30', 'NEW', '#fff1e0')):
    a_.axvspan(pd.Timestamp(a, tz='UTC'), pd.Timestamp(b, tz='UTC'), color=c, zorder=0)
    if a_ is ax2: ax2.text(pd.Timestamp(a, tz='UTC') + pd.Timedelta(hours=6), 0.12, n, transform=ax2.get_xaxis_transform(), fontsize=11, weight='bold', va='top')
ax.axhline(0, color='grey', lw=0.8)
ax.set_title(f'SIMULATED: F1 live rule (tiers, max 5 open, +30/-20/2m) + fp/ens agreement rules, cumulative SOL, mean of {ns} seeds', fontsize=12)
ax.set_ylabel('cumulative SOL (real live sizes 0.02-0.085)')
ax.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d %b'))
ax.legend(loc='upper left', fontsize=8.5, framealpha=0.95); ax.grid(alpha=0.3); ax2.grid(alpha=0.3)
ax2.set_ylabel('drop from peak (SOL)\nmean of seeds'); ax2.axhline(0, color='grey', lw=0.8)
ax2.xaxis.set_major_locator(matplotlib.dates.DayLocator(interval=2)); ax2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%d %b'))
fig.tight_layout(); fig.savefig(OUT, dpi=120); print('saved', OUT)
