import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
L = pd.read_parquet('/root/aiden-bot/research/f1fix/legs_final.parquet', columns=['ts', 'sol', 'leg', 'var', 'seed'])
fig, ax = plt.subplots(figsize=(13, 6))
for lab, v, pure, col in (('pure F1', 'V0', True, 'tab:blue'), ('F1 + purple', 'V0', False, 'tab:purple'), ('V1F alone', 'V1F', True, 'tab:orange'), ('V1F + purple (live)', 'V1F', False, 'tab:green')):
    for s in (1, 2, 3, 4):
        g = L[(L['var'] == v) & (L.seed == s)]
        if pure: g = g[g.leg == 1]
        g = g.sort_values('ts')
        ax.plot(pd.to_datetime(g.ts, unit='s'), g.sol.cumsum(), color=col, lw=1.8 if s == 1 else 0.8, alpha=1 if s == 1 else 0.4, label=lab + ' (4 seeds)' if s == 1 else None)
for d, t in (('2026-11-17', 'TEST'), ('2026-11-26', 'NEW'), ('2026-12-02', '2 Dec')):
    ax.axvline(pd.Timestamp(d), color='grey', ls=':'); ax.text(pd.Timestamp(d), 0, ' ' + t, color='grey')
ax.axhline(0, color='k', lw=0.5); ax.grid(alpha=0.3); ax.legend(loc='upper left')
ax.set_title('SIMULATED: pure F1 vs F1+purple vs V1F vs V1F+purple (no factory veto), 30 Oct -> 2 Dec 12:57 UTC'); ax.set_ylabel('cumulative SOL')
plt.tight_layout(); plt.savefig('/root/aiden-bot/research/live/pnl_compare3.png', dpi=110)
