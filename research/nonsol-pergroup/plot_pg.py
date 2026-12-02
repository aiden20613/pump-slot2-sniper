"""Chart: cumulative SOL at 0.05 per group (G1/G2/G3/REF q98, seed mean + min..max band) + combined panels vs SOL F1.
    /root/.hermes/venvs/img/bin/python plot_pg.py [tag]  -> <tag>pnl_pergroup.png
"""
import csv, json, sys
from collections import defaultdict
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R = '/root/aiden-bot/research/nonsol-pergroup'
TAG = sys.argv[1] if len(sys.argv) > 1 else ''
d = defaultdict(dict)  # (group, variant, q) -> seed -> {day: sol}
for r in csv.DictReader(open(f'{R}/{TAG}daily.csv')):
    d[(r['group'], r['variant'], r['q'])].setdefault(int(r['seed']), {})[r['day']] = float(r['sol05'])
ch = json.load(open(f'{R}/{TAG}choice.json'))
days = sorted({k for v in d.values() for s in v.values() for k in s})
x = np.arange(len(days))
def curve(key):
    if key not in d: return None
    M = np.array([[d[key][s].get(dy, 0.0) for dy in days] for s in sorted(d[key])]).cumsum(1)
    return M.mean(0), M.min(0), M.max(0), len(M)
def shade(ax):
    i1, i2 = days.index('2026-11-17'), days.index('2026-11-25')
    ax.axvspan(-0.5, i1 - 0.5, color='#eef3ff', zorder=0); ax.axvspan(i1 - 0.5, i2 - 0.5, color='#fff1e6', zorder=0)
    ax.axvspan(i2 - 0.5, len(days) - 0.5, color='#eaf7ea', zorder=0); ax.axhline(0, color='k', lw=0.6)
    yl = ax.get_ylim()
    for t, i in (('TUNE', 0), ('TEST', i1), ('EXT', i2)): ax.text(i - 0.3, yl[1], t, va='top', fontsize=7, color='#555')
    ax.set_xticks(x[::4]); ax.set_xticklabels([dy[5:] for dy in days[::4]], fontsize=7, rotation=45)
def line(ax, key, label, color, lw=1.4):
    c = curve(key)
    if c is None: return
    m, lo, hi, n = c
    ax.plot(x, m, color=color, lw=lw, label=f'{label}: {m[-1]:+.2f}'); ax.fill_between(x, lo, hi, color=color, alpha=0.15)
COL = {'G1': '#1f77b4', 'G2': '#2ca02c', 'G3': '#9467bd', 'REF': '#d62728'}
fig, axs = plt.subplots(4, 2, figsize=(15, 17)); axs = axs.ravel()
for ax, G in zip(axs, ['PUMP', 'xStocks', 'SPCX', 'TTWO', 'other']):
    for v in ('G1', 'G2', 'G3', 'REF'): line(ax, (G, v, 'q98'), f'{v} q98' if v != 'REF' else 'REF pooled C, group q98', COL[v])
    c = ch['choice'].get(G)
    if c and c['q'] == 'q99': line(ax, (G, c['variant'], 'q99'), f'{c["variant"]} q99 (TUNE choice)', 'k', 1.0)
    shade(ax); ax.set_title(f'{G}  (TUNE choice: {c["variant"] + " " + c["q"] if c else "none positive -> no trade"})', fontsize=10)
    ax.legend(fontsize=7, loc='lower left'); ax.set_ylabel('cum SOL @0.05')
ax = axs[5]
line(ax, ('COMBINED', 'chosen', 'mix'), 'per-group TUNE choices combined', 'k', 2)
line(ax, ('COMBINED', 'REF same groups', 'q98'), 'REF q98 same groups', COL['REF'])
line(ax, ('COMBINED', 'REF all 5', 'q98'), 'REF q98 all 5 groups', '#ff9896')
line(ax, ('pooled', 'C pooled', 'q98'), 'C pooled cut q98 (all non-SOL)', '#8c564b', 1.0)
for v in ('G1', 'G2', 'G3'): line(ax, ('COMBINED', f'{v} all 5', 'q98'), f'{v} q98 all 5', COL[v], 1.0)
shade(ax); ax.set_title('non-SOL combined (5 groups)', fontsize=10); ax.legend(fontsize=7, loc='lower left')
ax = axs[6]
line(ax, ('SOL', 'SOL F1', 'q98'), 'SOL F1 q98 (live SOL bot recipe)', '#ff7f0e', 2)
line(ax, ('COMBINED', 'chosen', 'mix'), 'non-SOL per-group choices', 'k', 2)
line(ax, ('COMBINED', 'REF all 5', 'q98'), 'non-SOL REF q98 all 5', COL['REF'])
shade(ax); ax.set_title('next to the SOL bot (same scale)', fontsize=10); ax.legend(fontsize=7, loc='upper left')
axs[7].axis('off')
axs[7].text(0, 0.9, 'Cumulative SOL at 0.05 SOL/buy, fees incl., swap cost 0.\nLines = seed mean (11, 22), band = seed min..max.\n'
            'Buys: established quotes, score >= yesterday\'s per-group q98/q99;\nno trade when yesterday had < 200 established rows of the group.\n'
            'Shading: TUNE 10-30..11-16 | TEST 11-17..11-24 | EXT 11-25..11-29.\nPAPER research only.', fontsize=9, va='top')
fig.suptitle('Non-SOL per-quote-group F1 models vs pooled C (+30/-20/120 s, nightly retrain)', fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.98)); fig.savefig(f'{R}/{TAG}pnl_pergroup.png', dpi=110)
print(f'{R}/{TAG}pnl_pergroup.png')
