"""V1F (no purple, no factory = live now): dynamic cutoff (yesterday's q98 of own scores, as live) vs FIXED score thresholds.
Walk-forward V1F scores seeds 1-4 (research/f1fix/cache/scores), outcome ret from f1fix meta (+30/-20/120 s).
Tiers 0.0425 x [0.5,1,1,1,2] by margin over the threshold used. P&L size*(ret+0.006)-0.0006. Max-5-open cap ignored (small)."""
import numpy as np, pandas as pd
C = '/root/aiden-bot/research/f1fix/cache'
M = pd.read_parquet(f'{C}/meta.parquet', columns=['mint', 'ts', 'ret']).drop_duplicates('mint').set_index('mint')
E = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MU = np.array([.5, 1, 1, 1, 2])
days = pd.date_range('2026-10-30', '2026-12-02').strftime('%Y-%m-%d')
PER = {'TUNE 30Oct-16Nov': ('2026-10-30', '2026-11-16'), 'TEST 17-25Nov': ('2026-11-17', '2026-11-25'),
       'NEW 26Nov-1Dec': ('2026-11-26', '2026-12-01'), '2 Dec*': ('2026-12-02', '2026-12-02')}
S = {s: pd.concat([pd.read_parquet(f'{C}/scores/V1F_s{s}_{d}.parquet') for d in days]) for s in (1, 2, 3, 4)}
for s in S:
    x = S[s].set_index('mint').join(M, how='inner'); S[s] = x.dropna(subset=['ret']).sort_values('ts')
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0
RULES = [('dynamic q98 (live)', None)] + [(f'fixed {t:.3f}', t) for t in (0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050)]
print('cutoff per day (seed 1, dynamic):', ' '.join(f"{d[5:]}:{g.cut.iloc[0]:.3f}" for d, g in S[1].groupby('day') if d >= '2026-11-20'))
for p, (a, b) in PER.items():
    nd = len(pd.date_range(a, b)) if b < '2026-12-02' else 17.5 / 24
    print(f'== {p}   SOL/day | max dip mean (worst) | buys/day | rugs')
    for lab, t in RULES:
        r = []
        for s in (1, 2, 3, 4):
            x = S[s][(S[s].day >= a) & (S[s].day <= b)]
            cut = x.cut if t is None else t
            k = x[x.s >= cut]; m = (k.s - (k.cut if t is None else t)).to_numpy()
            sol = 0.0425 * MU[np.searchsorted(E, m, 'left')] * (k.ret.to_numpy() + 0.006) - 0.0006
            r.append((sol.sum() / nd, dd(sol), len(k) / nd, (k.ret < -.4).mean() * 100))
        r = np.array(r)
        print(f'  {lab:20s} {r[:,0].mean():+.2f}  dip {r[:,1].mean():+.2f} ({r[:,1].min():+.2f})  {r[:,2].mean():5.0f}/day  rugs {r[:,3].mean():3.0f}%')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(13, 6))
for (lab, t), col in zip([RULES[0], RULES[3], RULES[4], RULES[5]], ['black', 'tab:blue', 'tab:green', 'tab:orange']):
    for s in (1, 2, 3, 4):
        x = S[s]; cut = x.cut if t is None else t; k = x[x.s >= cut]; m = (k.s - (k.cut if t is None else t)).to_numpy()
        sol = 0.0425 * MU[np.searchsorted(E, m, 'left')] * (k.ret.to_numpy() + 0.006) - 0.0006
        ax.plot(pd.to_datetime(k.ts, unit='s'), np.cumsum(sol), color=col, lw=1.8 if s == 1 else .7, alpha=1 if s == 1 else .4, label=lab + ' (4 seeds)' if s == 1 else None)
for d, tt in (('2026-11-17', 'TEST'), ('2026-11-26', 'NEW'), ('2026-12-02', '2 Dec')): ax.axvline(pd.Timestamp(d), color='grey', ls=':'); ax.text(pd.Timestamp(d), 0, ' ' + tt, color='grey')
ax.legend(loc='upper left'); ax.grid(alpha=.3); ax.set_ylabel('cumulative SOL (base 0.0425)')
ax.set_title('SIMULATED V1F (no purple, no factory): dynamic q98 cutoff vs fixed thresholds, 30 Oct -> 2 Dec 17:30')
plt.tight_layout(); plt.savefig('/root/aiden-bot/research/live/pnl_fixed_vs_dyn.png', dpi=105)
