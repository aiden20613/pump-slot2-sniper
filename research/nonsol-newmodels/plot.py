"""Chart: cumulative SOL at 0.05 a buy (flat), seed mean (line) + min..max band, best variant of each family on NON-SOL vs the
non-SOL BASE; bottom panel (same y scale): the SOL bot (V1F live rule, facgate BASE legs, 4 seeds) and the same non-SOL lines.
usage: plot.py TAG OUT.png 'var|src' ['var|src' ...]"""
import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
NM = '/root/aiden-bot/research/nonsol-newmodels'
TAG, OUT = sys.argv[1], sys.argv[2]; SEL = [a.split('|') for a in sys.argv[3:]]
L = pd.read_parquet(f'{NM}/legs_{TAG}.parquet')
days = pd.date_range('2026-10-30', '2026-11-29').strftime('%Y-%m-%d')
def curve(K):
    """daily cumulative per seed -> (mean, lo, hi) over days"""
    P = K.groupby(['seed', 'tday']).sol.sum().unstack(0).reindex(days).fillna(0).cumsum()
    return P.mean(axis=1), P.min(axis=1), P.max(axis=1), P.shape[1]
fig, ax = plt.subplots(2, 1, figsize=(15, 11), sharex=True, gridspec_kw=dict(height_ratios=[1.3, 1]))
x = pd.to_datetime(days)
cols = plt.cm.tab10(np.linspace(0, 1, 10))
lines = [(v, s) for v, s in SEL]
base = [v for v in L['var'].unique() if v.startswith('non-SOL BASE')]
for i, (v, s) in enumerate(lines + [(b, '-') for b in base]):
    K = L[(L['var'] == v) & (L.src == s)]
    if not len(K): continue
    m, lo, hi, n = curve(K)
    lab = f'{v} [{ {"S": "SOL-trained", "N": "non-SOL-trained", "P": "pooled", "-": "imported"}[s]}] {n} seeds: total {m.iloc[-1]:+.2f}'
    st = '--' if v.startswith('non-SOL BASE') else '-'
    for a in ax:
        a.plot(x, m.to_numpy(), st, color=cols[i % 10], lw=1.8, label=lab); a.fill_between(x, lo.to_numpy(), hi.to_numpy(), color=cols[i % 10], alpha=0.15)
S = pd.read_parquet('/root/aiden-bot/research/facgate/legs_final.parquet'); S = S[(S['var'] == 'BASE') & (S.tday <= '2026-11-29')]
m, lo, hi, n = curve(S)
ax[1].plot(x, m.to_numpy(), color='k', lw=2.2, label=f'SOL bot (V1F live rule, tiers x0.0425, max 5) {n} seeds: total {m.iloc[-1]:+.2f}')
ax[1].fill_between(x, lo.to_numpy(), hi.to_numpy(), color='k', alpha=0.15)
for a, t in zip(ax, ('NON-SOL (zoomed): best variant of each family (TUNE choice) vs non-SOL BASE (established quotes, 0.05 a buy, max 5 open)',
                     'Same scale for both: the SOL bot vs the non-SOL lines above')):
    for d0 in ('2026-11-17', '2026-11-25'): a.axvline(pd.Timestamp(d0), color='grey', ls=':', lw=1)
    a.axhline(0, color='grey', lw=0.8); a.set_title(t); a.set_ylabel('cumulative SOL'); a.legend(fontsize=8, loc='upper left'); a.grid(alpha=0.3)
ax[0].text(pd.Timestamp('2026-11-05'), ax[0].get_ylim()[1] * 0.9 if ax[0].get_ylim()[1] > 0 else 0, 'TUNE', color='grey')
ax[0].text(pd.Timestamp('2026-11-19'), ax[0].get_ylim()[1] * 0.9 if ax[0].get_ylim()[1] > 0 else 0, 'TEST', color='grey')
ax[0].text(pd.Timestamp('2026-11-26'), ax[0].get_ylim()[1] * 0.9 if ax[0].get_ylim()[1] > 0 else 0, 'EXT', color='grey')
plt.tight_layout(); plt.savefig(OUT, dpi=110); print('saved', OUT)
