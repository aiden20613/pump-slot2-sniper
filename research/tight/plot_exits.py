import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = pd.read_parquet('/root/aiden-bot/research/tight/curves_exits_s1.parquet')
fig, ax = plt.subplots(figsize=(11, 5.5))
for k, st in (('+30/-20/2m NOW | top 2%', dict(lw=2.4, c='k')),
              ('+30/-20/5m old picks | top 2% skip half tier', dict(c='tab:blue')),
              ('+30/-20/5m old picks | top 1%', dict(c='tab:green')),
              ('+50/-30/5m retrained | top 1%', dict(c='tab:orange')),
              ('+100/-60/2m retrained | top 1%', dict(c='tab:red'))):
    x = C.loc[k]; ax.plot(pd.to_datetime(x.ts, unit='s'), x.c, label=k, **st)
ax.axvline(pd.Timestamp('2026-11-17'), ls='--', c='gray')
ax.set_title('Tighter filters on other exit rules (seed 1, simulated, max 5 open)'); ax.set_ylabel('cumulative SOL'); ax.grid(alpha=.3); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig('/root/.hermes/cache/scratch/clf/pnl_tight_exits.png', dpi=110)
