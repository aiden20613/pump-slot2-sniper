"""Chart: real live whale bot net vs c2 applied to the same real trades, plus backtest live rule vs c2 (0.03 SOL),
30 Nov -> now. run after compare_ext.py: /root/.hermes/venvs/img/bin/python plot_live_vs_c2.py"""
import json, datetime as dt
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md
S = '/root/.hermes/cache/scratch/walletlink/pit'; OUT = '/root/aiden-bot/research/walletlink/pit'
C = json.load(open(f'{S}/ext/curves_ext.json')); D = json.load(open(f'{S}/ext/compare.json'))
u = lambda xs: [dt.datetime.utcfromtimestamp(x) for x in xs]
fig, ax = plt.subplots(figsize=(13, 6.5))
for k, lab, col, ls in (('a live rule', 'backtest: live rule (dev N1 M60) 0.03', '#888888', '-'),
                        ('c2 linked to the trigger whale cluster only', 'backtest: c2 0.03', '#2ca02c', '-')):
    c = C[k]['c']; ax.plot(u(C[k]['t']), c, color=col, ls=ls, lw=1.4, label=f'{lab}: {c[-1]:+.2f} SOL, {len(c)} buys')
t = np.array(D['live_t']); n = np.array(D['live_net']); k = np.array(D['live_c2'], bool)
ax.plot(u(t), np.cumsum(n), color='#d62728', lw=2.2, label=f'REAL live bot: {n.sum():+.2f} SOL, {len(n)} buys')
ax.plot(u(t[k]), np.cumsum(n[k]), color='#1f77b4', lw=2.2, label=f'REAL trades c2 would keep: {n[k].sum():+.2f} SOL, {int(k.sum())} buys')
v = dt.datetime.utcfromtimestamp(D['t0'])
ax.axvline(v, color='k', ls='--', lw=1); ax.axvline(dt.datetime(2026, 12, 5), color='k', ls=':', lw=0.8)
ax.text(v, ax.get_ylim()[1] * 0.97, '  5 Dec 10:17 UTC: live bot starts', va='top', fontsize=9)
ax.text(dt.datetime(2026, 12, 5), ax.get_ylim()[1] * 0.90, 'unseen from 5 Dec 00:00  ', va='top', ha='right', fontsize=8)
ax.axhline(0, color='k', lw=0.5)
ax.set_title('Live whale bot (real fills) vs wallet-link rule c2 — backtest = stored slot-2 results, max 5 open (UTC)')
ax.set_ylabel('cumulative net, SOL'); ax.xaxis.set_major_formatter(md.DateFormatter('%d %b')); ax.grid(alpha=.3)
ax.legend(loc='upper left', fontsize=9)
plt.tight_layout(); plt.savefig(f'{OUT}/pnl_live_vs_c2.png', dpi=110)
print('ok')
