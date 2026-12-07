"""Chart: cumulative P&L (0.03 SOL/buy, max 5 open) live exit vs best single exit vs fair per-group exits. img venv python."""
import pickle, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = '/root/.hermes/cache/scratch/whaleexit'; OUT = '/root/aiden-bot/research/whaleexit'
C = pickle.load(open(f'{S}/curves.pkl', 'rb')); res = C['res']; A = 'ALL BUYS'
show = [((A, 'live'), 'live exit now: +30% / -20% / 120 s', 'black', '-', 2.8),
        ((A, 'best1'), f"best single exit (picked in hindsight): {C['best1']}", 'tab:orange', '-', 1.6),
        ((A, 'fair', 'one'), 'one exit, picked fairly from earlier days', 'tab:green', '-', 1.6),
        ((A, 'fair', 'w_user'), 'FAIR per-whale exits (earlier days only)', 'tab:blue', '-', 2.2),
        ((A, 'fair', 'wgrp'), 'FAIR per-group exits: FhQt6N / ENa7 / other', 'tab:purple', '-', 1.6),
        ((A, 'hind', 'w_user'), 'per-whale exits picked in HINDSIGHT (not reachable)', 'grey', ':', 1.6)]
fig, ax = plt.subplots(figsize=(13, 6.5))
for k, lab, col, ls, lw in show:
    s = res[k]
    ax.plot(pd.to_datetime(s['ts'], unit='s'), s['curve'], color=col, ls=ls, lw=lw,
            label=f"{lab}: {s['pnl']:+.2f} SOL, worst drop {s['dd']:.2f}")
ax.axhline(0, color='k', lw=.5); ax.grid(alpha=.3); ax.legend(fontsize=9, loc='upper left')
ax.set_ylabel('total SOL (0.03 SOL per buy, max 5 open)')
ax.set_title(f"Whale bot: exit rules per whale group, {C['DAYS'][0][5:]} -> {C['DAYS'][-1][5:]} (all {len(res[(A, 'live')]['ts'])} live-rule buys)")
plt.tight_layout(); plt.savefig(f'{OUT}/pnl_whaleexit.png', dpi=100); print(f'{OUT}/pnl_whaleexit.png')
