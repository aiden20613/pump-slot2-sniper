"""Chart: current live rule REPLAY (V1F + purple, 4 seeds, and old F1 V0 + purple for reference) vs REAL live trading P&L, 24 Nov -> now."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
S = 1795478400
L = pd.read_parquet('/root/aiden-bot/research/f1fix/legs_final.parquet', columns=['ts', 'sol', 'var', 'seed'])
L = L[(L.ts >= S) & L['var'].isin(['V0', 'V1F'])]
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= S: T[t['id']] = t
R = pd.DataFrame([dict(ts=t['opened_at'], sol=t.get('chain_net_sol', t.get('net_sol')) or 0) for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')]).sort_values('ts')
fig, ax = plt.subplots(figsize=(13, 6.5))
dt = lambda x: pd.to_datetime(x, unit='s')
end = R.ts.max()
out = []
for v, col, lab in (('V1F', 'tab:green', 'REPLAY current rule: V1F + purple'), ('V0', 'tab:blue', 'REPLAY old F1 + purple')):
    for s in sorted(L[L['var'] == v].seed.unique()):
        g = L[(L['var'] == v) & (L.seed == s)].sort_values('ts'); c = g.sol.cumsum()
        ax.plot(dt(g.ts), c, color=col, alpha=0.35 if s != 1 else 0.9, lw=1.0 if s != 1 else 1.8, label=f'{lab} (4 seeds)' if s == 1 else None)
        out.append((v, s, c.iloc[-1], float((c - np.maximum.accumulate(np.maximum(c, 0))).min()), dt(g.ts.max())))
c = R.sol.cumsum()
ax.plot(dt(R.ts), c, color='black', lw=2.4, label='REAL live trading (rules changed over time)')
for t, txt in ((1795747762, 'rug model on'), (1795797058, 'rug model off'), (1796142755, 'factory 0.3 on'), (1796183869, 'purple on'), (1796215285, 'factory off'), (1796226139, 'V1F on'), (1796227277, 'pause/resume'), (1796229682, 'paused')):
    ax.axvline(dt(t), color='grey', ls=':', lw=0.8); ax.text(dt(t), ax.get_ylim()[1] if False else 0, ' ' + txt, rotation=90, fontsize=7, va='bottom', color='grey')
ax.axhline(0, color='k', lw=0.5)
ax.set_title('Aiden live bot: REAL P&L vs REPLAY of the current rule (simulated), 24 Nov -> 2 Dec (UTC)')
ax.set_ylabel('cumulative SOL'); ax.legend(loc='upper left', fontsize=9); ax.grid(alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.tight_layout(); plt.savefig('/root/aiden-bot/research/live/pnl_live_vs_replay.png', dpi=110)
print(f'REAL: net {c.iloc[-1]:+.3f}, max dip {float((c - np.maximum.accumulate(np.maximum(c, 0))).min()):+.3f}, peak {c.max():+.3f}, trades {len(R)}')
for o in out: print(f'{o[0]} seed {o[1]}: net {o[2]:+.3f}, max dip {o[3]:+.3f}, to {o[4]:%d %b %H:%M}')
