"""P&L chart for the tighter non-SOL cutoffs: cumulative SOL at 0.05 SOL a buy, mean of 4 seeds, B and C panels."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/root/aiden-bot/research/nonsol-live'
P = pd.read_parquet(f'{R}/tight_picks.parquet')
P['sol'] = 0.05 * (P.ret + 0.006) - 0.0006 - 0.00006
days = pd.date_range('2026-10-30', '2026-11-24').strftime('%Y-%m-%d')
fig, ax = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
for a, v in zip(ax, ['B', 'C']):
    for q in ['q98', 'q99', 'q99.5', 'q99.8', 'q99.9']:
        o = f'{v} {q}'; x = P[P.option == o]
        d = x.groupby(['seed', 'day']).sol.sum().unstack(0).reindex(days).fillna(0)
        cum = d.cumsum(); m = cum.mean(axis=1)
        n = len(x) / 4 / len(days)
        a.plot(pd.to_datetime(days), m.values, label=f'{q} ({n:.0f} buys/day): {m.iloc[-1]:+.2f} SOL', lw=2)
        a.fill_between(pd.to_datetime(days), cum.min(axis=1), cum.max(axis=1), alpha=0.08)
    for lo, hi, c in [('2026-10-30', '2026-11-08', 'tab:blue'), ('2026-11-09', '2026-11-16', 'tab:orange'), ('2026-11-17', '2026-11-24', 'tab:red')]:
        a.axvspan(pd.Timestamp(lo), pd.Timestamp(hi) + pd.Timedelta(days=1), color=c, alpha=0.04)
    a.axhline(0, color='k', lw=0.6)
    a.set_title({'B': 'B: same live pipeline, trained on non-SOL coins', 'C': 'C: pooled SOL + non-SOL model'}[v])
    a.legend(loc='upper left', fontsize=9); a.grid(alpha=0.3); a.tick_params(axis='x', rotation=30)
ax[0].set_ylabel('cumulative SOL at 0.05 SOL a buy (mean of 4 seeds; band = seed min..max)')
fig.suptitle('SIMULATED: non-SOL coins, live F1 rule, tighter cutoffs (established quotes, no swap cost)  |  shading: VAL / TEST / 11-17..11-24')
fig.tight_layout(); fig.savefig(f'{R}/pnl_nonsol_tight.png', dpi=110)
print('ok')
