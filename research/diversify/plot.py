"""Chart (matplotlib venv): cumulative SOL, mean of seeds. env TAG, SIZES='cand=size,...' (legend), OUT"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
DV = '/root/aiden-bot/research/diversify'; TAG = os.environ.get('TAG', 'final')
D = pd.read_parquet(f'{DV}/curves_plot_{TAG}.parquet'); ns = D.seed.nunique()
SZ = dict(x.split('=') for x in os.environ.get('SIZES', '').split(',') if x)
LBL = os.environ.get('LABELS', '')
LB = dict(x.split('=', 1) for x in LBL.split(';') if x)
fig, ax = plt.subplots(2, 1, figsize=(13, 9), sharex=True, gridspec_kw={'height_ratios': [3, 2]})
cols = {'V1F alone': 'black'}; pal = ['tab:blue', 'tab:green', 'tab:orange', 'tab:purple']
T0 = 1793318400  # 2026-10-30
def ddv(c): return float((c - np.maximum.accumulate(np.maximum(c, 0))).min())
i = 0
for line in ['V1F alone'] + [l for l in D.line.unique() if l.startswith('V1F +')] + [l for l in D.line.unique() if l.endswith('alone') and l != 'V1F alone']:
    g = D[D.line == line].sort_values('ts'); c = np.cumsum(g.sol.to_numpy()) / ns
    t = pd.to_datetime(g.ts, unit='s')
    nd = (g.ts.max() - T0) / 86400
    dds = [ddv(np.cumsum(h.sort_values('ts').sol.to_numpy())) for _, h in g.groupby('seed')]
    name = line
    for k, v in LB.items(): name = name.replace(k, v)
    lab = f'{name}: {c[-1]:+.1f} SOL ({c[-1]/nd:+.2f}/day), max DD mean {np.mean(dds):.2f} worst {min(dds):.2f}'
    if line == 'V1F alone': col, ls, axn = 'black', '-', 0
    elif line.startswith('V1F +'): col, ls, axn = pal[i % 4], '-', 0; i += 1
    else: col, ls, axn = None, '--', 1
    ax[axn].plot(t, c, color=col, ls=ls, lw=1.6, label=lab)
for a_ in ax:
    for (s, e, n, fc) in (('2026-10-30', '2026-11-17', 'TUNE', '#f2f2f2'), ('2026-11-17', '2026-11-26', 'TEST', '#e6f0ff'),
                          ('2026-11-26', '2026-12-02', 'NEW', '#fff3e0'), ('2026-12-02', '2026-12-03', '2 Dec', '#ffe6e6')):
        a_.axvspan(pd.Timestamp(s), pd.Timestamp(e), color=fc, zorder=0)
        a_.text(pd.Timestamp(s), 0.01, ' ' + n, transform=a_.get_xaxis_transform(), va='bottom', fontsize=9, color='grey')
    a_.legend(loc='upper left', fontsize=8.5); a_.grid(alpha=.3); a_.set_ylabel('cumulative SOL (mean of seeds)')
ax[0].set_title(f'SIMULATED: V1F (fixed 0.025 line, 0.06375 tiers) alone vs V1F + second wallet  ({ns} seeds, +30/-20/2m, max 5 open per wallet)')
ax[1].set_title('second wallet alone (its own size)', fontsize=10)
ax[1].xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.setp(ax[1].get_xticklabels(), rotation=45)
plt.tight_layout(); plt.savefig(os.environ.get('OUT', f'{DV}/pnl_diversify.png'), dpi=110); print('saved')
