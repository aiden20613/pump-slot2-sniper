import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = pd.read_parquet('/root/aiden-bot/research/tight/curves_s1.parquet')
fig, ax = plt.subplots(figsize=(11, 5.5))
for k, st in (('top 2% (NOW)', dict(lw=2.4, c='k')), ('top 2%, skip half-size tier', dict(c='tab:blue')),
              ('top 1% (q99), same sizes', dict(c='tab:red')), ('top 1% (q99), own tiers', dict(c='tab:orange')),
              ('top 1% (q99), flat 0.0425', dict(c='tab:green'))):
    x = C.loc[k]; ax.plot(pd.to_datetime(x.ts, unit='s'), x.c, label=k, **st)
ax.axvline(pd.Timestamp('2026-11-17'), ls='--', c='gray'); ax.text(pd.Timestamp('2026-11-17'), ax.get_ylim()[1] * 0.95, ' TEST', color='gray')
ax.set_title('Top 2% vs top 1% (seed 1, simulated, exits +30/-20/2m, max 5 open)'); ax.set_ylabel('cumulative SOL'); ax.grid(alpha=.3); ax.legend()
fig.tight_layout(); fig.savefig('/root/.hermes/cache/scratch/clf/pnl_tight.png', dpi=110)
