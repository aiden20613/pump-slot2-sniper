"""Chart: cumulative P&L (SOL) of variants a-d (+c2) point-in-time, 30 Nov - 6 Dec, line at 5 Dec 00:00 UTC (out-of-sample).
run: /root/.hermes/venvs/img/bin/python plot_pit.py"""
import json, datetime as dt
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md
S = '/root/.hermes/cache/scratch/walletlink/pit'; OUT = '/root/aiden-bot/research/walletlink/pit'
C = json.load(open(f'{S}/curves.json'))
show = [('a live rule', 'a  live rule (dev N1 M60)', '#888888'), ('b linked copies only', 'b  linked copies only', '#1f77b4'),
        ('c skip copies linked to another cluster', 'c  skip copies linked to ANOTHER cluster', '#ff7f0e'),
        ('c2 linked to the trigger whale cluster only', 'c2 copy linked to the triggering whale\'s own cluster', '#2ca02c'),
        ('d cluster trigger (no dev match)', 'd  cluster trigger (whale of the cluster in last 60 min)', '#9467bd')]
fig, ax = plt.subplots(figsize=(13, 6.5))
for k, lab, col in show:
    t = [dt.datetime.utcfromtimestamp(x) for x in C[k]['t']]; c = C[k]['c']
    ax.plot(t, c, label=f"{lab}: {c[-1]:+.2f} SOL, {len(c)} buys", color=col, lw=2 if k.startswith('c2') else 1.4)
v = dt.datetime(2026, 12, 5)
ax.axvline(v, color='k', ls='--', lw=1)
ax.text(v, ax.get_ylim()[1] * 0.97, '  5 Dec: out-of-sample (5 Dec + 6 Dec 00-02:30 UTC)', va='top', fontsize=9)
ax.axhline(0, color='k', lw=0.5)
ax.set_title('Whale rule, point-in-time whale discovery + link clusters (0.03 SOL/buy, max 5 open, stored live-exit results)')
ax.set_ylabel('cumulative P&L, SOL'); ax.xaxis.set_major_formatter(md.DateFormatter('%d %b')); ax.grid(alpha=.3)
ax.legend(loc='upper left', fontsize=9)
plt.tight_layout(); plt.savefig(f'{OUT}/pnl_pit.png', dpi=110)
print('ok')
