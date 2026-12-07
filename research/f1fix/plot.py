"""Chart: cumulative SOL (SIMULATED, live rule: tiers + purple + max 5), mean over seeds, V0 vs chosen variants.
usage: plot.py LEGS.parquet OUT.png "V0,V1F,V1" "title"   (matplotlib venv)"""
import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
L = pd.read_parquet(sys.argv[1]); out = sys.argv[2]; vars_ = sys.argv[3].split(','); title = sys.argv[4]
L['t'] = pd.to_datetime(L.ts, unit='s', utc=True).dt.floor('h')
panels = [('TUNE 30 Oct-16 Nov + TEST 17-25 Nov (clean)', '2026-10-30', '2026-11-25'), ('NEW 26 Nov-1 Dec + 2 Dec 00-13h (2 Dec not clean)', '2026-11-26', '2026-12-02')]
fig, axs = plt.subplots(2, 1, figsize=(13, 9))
col = {'V0': 'black', 'V1': 'tab:blue', 'V1F': 'tab:green', 'V4t': 'tab:orange', 'V4w': 'tab:red', 'V2': 'tab:gray', 'V3': 'tab:purple'}
for ax, (nm, a, b) in zip(axs, panels):
    P = L[(L.day >= a) & (L.day <= b)]
    if not len(P): ax.set_visible(False); continue
    idx = pd.date_range(pd.Timestamp(a, tz='UTC'), P.t.max(), freq='h')
    for v in vars_:
        Q = P[P['var'] == v]
        if not len(Q): continue
        seeds = sorted(Q.seed.unique())
        H = Q.groupby(['seed', 't']).sol.sum().unstack(0).reindex(idx).fillna(0)
        cum = H.cumsum(); m = cum.mean(1)
        dds = [float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) for c in (np.cumsum(Q[Q.seed == s].sort_values('ts').sol.to_numpy()) for s in seeds)]
        nd = P.day.nunique()
        ax.plot(m.index, m.values, color=col.get(v), lw=2.2 if v == 'V0' else 1.6,
                label=f'{v}: {m.iloc[-1]:+.2f} SOL ({m.iloc[-1]/nd:+.2f}/day), max DD mean {np.mean(dds):.2f} / worst {min(dds):.2f}, {len(seeds)} seeds')
    ax.axhline(0, color='k', lw=0.5); ax.set_title(nm); ax.set_ylabel('cumulative SOL'); ax.legend(fontsize=9, loc='upper left'); ax.grid(alpha=0.3)
fig.suptitle(title + ' - SIMULATED'); fig.tight_layout(); fig.savefig(out, dpi=110); print('wrote', out)
