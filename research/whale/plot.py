import json, datetime as dt
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
CH = json.load(open('/root/.hermes/cache/scratch/whale/chart.json'))
fig, ax = plt.subplots(figsize=(11, 5.5))
for k, v in CH.items():
    ax.plot([dt.datetime.utcfromtimestamp(t) for t, _ in v], [c for _, c in v], label=f'{k}: {v[-1][1]:+.2f} SOL, {len(v)} buys')
ax.axhline(0, color='k', lw=.6); ax.grid(alpha=.3); ax.legend(loc='upper left')
ax.set_title('Whale-ride rules, 0.05 SOL/buy, live exits (+30/-20/120 s), max 5 open, 30 Nov - 4 Dec (UTC)')
ax.set_ylabel('cumulative P&L, SOL'); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig('pnl_whale.png', dpi=110)
