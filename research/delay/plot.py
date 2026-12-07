"""Chart: cumulative SOL (mean over seeds) baseline vs chosen delayed variants, one panel per model. SIMULATED.
usage: plot.py LEGS.parquet OUT.png VAR1,VAR2,..."""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
L = pd.read_parquet(sys.argv[1]); out = sys.argv[2]; vs = sys.argv[3].split(',')
LAB = {'STORED': 'now: buy at slot 2', 'T0': 'slot 2 (own sim)'}
def lab(v):
    if v in LAB: return LAB[v]
    a, g, tl = v.split('_'); gg = {'g1': 'if not dumped', 'g2': 'if still up', 'g3': 'always'}[g]
    return f'buy at {a[1:]} s {gg}' + (' (sell by 120 s after create)' if tl == 'c' else '')
models = [m for m in ('V1F', 'V0') if m in set(L.model)]
import matplotlib.dates as mdates
RL = sys.argv[4] if len(sys.argv) > 4 else None
fig, axs = plt.subplots(len(models) + (1 if RL else 0), 1, figsize=(12, 5.2 * (len(models) + (1 if RL else 0))), squeeze=False)
for ax, m in zip(axs[:, 0], models):
    for v in vs:
        K = L[(L.model == m) & (L['var'] == v)].copy(); ns = K.seed.nunique()
        K['t'] = pd.to_datetime(K.ts, unit='s'); K = K.sort_values('t')
        c = K.sol.cumsum() / ns
        dds = [float((lambda x: (np.cumsum(x) - np.maximum.accumulate(np.maximum(np.cumsum(x), 0))).min())(g.sort_values('ts').sol.to_numpy())) for _, g in K.groupby('seed')]
        nd = K.day.nunique()
        ax.plot(K.t, c, lw=2 if v in ('STORED',) else 1.4,
                label=f'{lab(v)}: {c.iloc[-1]:+.1f} SOL, {(K.leg == 1).sum() / ns / nd:.0f} buys/day, max DD {np.mean(dds):.2f} (whole period)')
    for a, b, col in (('2026-11-17', '2026-11-26', '#eef'), ('2026-11-26', '2026-12-03', '#efe')):
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color=col, zorder=0)
    ax.axvspan(pd.Timestamp('2026-12-02'), pd.Timestamp('2026-12-03'), color='#fdd', zorder=0)
    ax.set_title(f'SIMULATED delayed entry, model {m} ({ns} seeds avg), live rule tiers + purple 2nd buy, max 5 open')
    ax.set_ylabel('cumulative SOL'); ax.legend(loc='upper left', fontsize=9); ax.grid(alpha=.3)
    ax.text(pd.Timestamp('2026-11-17 06:00'), ax.get_ylim()[0], 'TEST', va='bottom'); ax.text(pd.Timestamp('2026-11-26 06:00'), ax.get_ylim()[0], 'NEW', va='bottom')
    ax.text(pd.Timestamp('2026-12-02 01:00'), ax.get_ylim()[0], '2 Dec', va='bottom')
for ax in axs[:, 0]: ax.xaxis.set_major_locator(mdates.DayLocator(interval=3)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
if RL:
    X = pd.read_parquet(RL); X = X[X.has].sort_values('t0'); X['t'] = pd.to_datetime(X.t0, unit='s'); ax = axs[-1, 0]
    for v, lb in (('REAL', 'REAL live bot (real sizes, real costs)'), ('T0', 'same coins, sim buy at slot 2'), ('T10_g2_n', 'same coins, buy at 10 s if still up'), ('T45_g1_n', 'same coins, buy at 45 s if not dumped')):
        c = X[v].cumsum(); d = float((c - np.maximum.accumulate(np.maximum(c, 0))).min())
        ax.plot(X.t, c, lw=2 if v == 'REAL' else 1.4, label=f'{lb}: {c.iloc[-1]:+.2f} SOL, max DD {d:.2f}')
    ax.axvspan(pd.Timestamp('2026-12-02'), X.t.max(), color='#fdd', zorder=0)
    ax.set_title(f'Aiden real live f1 buys 24 Nov - 2 Dec 16:48 UTC ({(X.leg != 2).sum()} buys) vs delayed entry on the same coins (recorded paths)')
    ax.set_ylabel('cumulative SOL'); ax.legend(loc='upper left', fontsize=9); ax.grid(alpha=.3)
    ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.tight_layout(); plt.savefig(out, dpi=110); print(out)
