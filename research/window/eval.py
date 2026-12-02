"""Evaluate training-window variants of F1 vs the current all-history F1 (research/rugwave scores). Live rule otherwise:
top 2% (yesterday's q98), tiers 0.0425 x [0.5,1,1,1,2] (live edges, and edges refit on TUNE margins), exits +30/-20/120s
(stored results), max 5 open. P&L = size*(ret+0.006) - 0.0006. TEST 17-25 Nov, TUNE 30 Oct-16 Nov."""
import heapq, os, sys, numpy as np, pandas as pd
W = '/root/aiden-bot/research/window'; RW = '/root/aiden-bot/research/rugwave'; S = '/root/.hermes/cache/scratch/exits2'
MULT = np.array([0.5, 1, 1, 1, 2]); LIVE = np.array([0.0065, 0.0155, 0.0292, 0.0549])
TUNE = ('2026-10-30', '2026-11-16'); TEST = ('2026-11-17', '2026-11-25')
DAYS = pd.date_range('2026-10-30', '2026-11-25').strftime('%Y-%m-%d').tolist()
TAGS = [t for t in ('ALL', 'w7', 'w10', 'w14', 'w21', 'h7', 'h14') if t == 'ALL' or all(os.path.exists(f'{W}/scores/{t}_s{s}_{d}.parquet') for s in (1, 2, 3, 4) for d in DAYS)]
NAME = {'ALL': 'all history (NOW)', 'w7': 'last 7 days', 'w10': 'last 10 days', 'w14': 'last 14 days', 'w21': 'last 21 days',
        'h7': 'all, half-weight every 7 d', 'h14': 'all, half-weight every 14 d'}
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mint', 'ts', 'ret', 'secs']).drop_duplicates('mint').set_index('mint')
def cap_keep(ts, secs, k=5):
    keep = np.ones(len(ts), bool); h = []
    for i in range(len(ts)):
        t = ts[i] + 0.5
        while h and h[0] <= t: heapq.heappop(h)
        if len(h) >= k: keep[i] = False; continue
        heapq.heappush(h, ts[i] + 0.5 + secs[i])
    return keep
def dd(x):
    c = np.cumsum(x); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
rows = []; curves = {}; daily = {}
for tag in TAGS:
    Ps = {}
    for s in (1, 2, 3, 4):
        f = (lambda d: f'{RW}/scores/F1_s{s}_{d}.parquet') if tag == 'ALL' else (lambda d: f'{W}/scores/{tag}_s{s}_{d}.parquet')
        P = pd.concat([pd.read_parquet(f(d)) for d in DAYS]); P = P[P.s >= P.cut].copy(); J = T.reindex(P.mint)
        P['ts'] = J.ts.to_numpy(float); P['ret'] = J.ret.to_numpy(); P['secs'] = J.secs.fillna(120).to_numpy()
        Ps[s] = P[np.isfinite(P.ret)].sort_values('ts').reset_index(drop=True)
    pool = pd.concat(Ps.values()); tp = pool[(pool.day >= TUNE[0]) & (pool.day <= TUNE[1])]
    for ename, E in (('live edges', LIVE), ('own edges', np.quantile((tp.s - tp.cut).to_numpy(), [.2, .4, .6, .8]))):
        if tag == 'ALL' and ename == 'own edges': continue
        for s, P in Ps.items():
            Y = P.copy(); Y['size'] = 0.0425 * MULT[np.searchsorted(E, (Y.s - Y.cut).to_numpy(), 'left')]
            Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006; Y = Y[cap_keep(Y.ts.to_numpy(), Y.secs.to_numpy())]
            if s == 1 and ename == 'live edges': curves[tag] = Y[['ts', 'sol']].assign(c=Y.sol.cumsum())
            daily.setdefault((tag, ename), []).append(Y.groupby('day').sol.sum())
            for per, (a, b) in (('TEST', TEST), ('TUNE', TUNE)):
                K = Y[(Y.day >= a) & (Y.day <= b)]; nd = sum(a <= d <= b for d in DAYS)
                rows.append(dict(tag=tag, e=ename, seed=s, per=per, sol=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()), n=len(K) / nd,
                                 rug=(K.ret < -.4).mean(), pb=K.ret.mean(), worst=K.groupby('day').sol.sum().min()))
G = pd.DataFrame(rows); G.to_csv(f'{W}/runs.csv', index=False)
A = G.groupby(['tag', 'e', 'per']).agg(sol=('sol', 'mean'), dd=('dd', 'mean'), ddw=('dd', 'min'), n=('n', 'mean'), rug=('rug', 'mean'),
                                       pb=('pb', 'mean'), worst=('worst', 'mean')).reset_index()
g = lambda t, e, p, c: A[(A.tag == t) & (A.e == e) & (A.per == p)][c].iloc[0]
keys = sorted({(r.tag, r.e) for r in A.itertuples()}, key=lambda k: -g(*k, 'TEST', 'dd'))
base = G[(G.tag == 'ALL')].set_index(['seed', 'per']).dd
out = ['SIMULATED walk-forward F1, 4 seeds (mean / worst seed), top 2%, tiers, exits +30/-20/2m, max 5 open. TEST 17-25 Nov, TUNE 30 Oct-16 Nov.',
       f"{'training data':30s} {'sizes':10s} TEST/d   DD    wDD  wDay buys/d rug% perbuy | TUNE/d   DD    wDD | seeds DD better (TEST, TUNE)"]
for k in keys:
    x = G[(G.tag == k[0]) & (G.e == k[1])].set_index(['seed', 'per']).dd
    bt = sum(x[(s, 'TEST')] > base[(s, 'TEST')] for s in (1, 2, 3, 4)); bu = sum(x[(s, 'TUNE')] > base[(s, 'TUNE')] for s in (1, 2, 3, 4))
    out.append(f"{NAME[k[0]]:30s} {k[1]:10s} {g(*k,'TEST','sol'):+.3f} {g(*k,'TEST','dd'):+.3f} {g(*k,'TEST','ddw'):+.3f} {g(*k,'TEST','worst'):+.2f} "
               f"{g(*k,'TEST','n'):5.0f} {g(*k,'TEST','rug')*100:4.1f} {g(*k,'TEST','pb')*100:+5.1f}% | {g(*k,'TUNE','sol'):+.3f} {g(*k,'TUNE','dd'):+.3f} {g(*k,'TUNE','ddw'):+.3f} | "
               + ('-' if k[0] == 'ALL' else f'{bt}/4, {bu}/4'))
dl = pd.DataFrame({f'{t}': pd.concat(v, axis=1).mean(axis=1) for (t, e), v in daily.items() if e == 'live edges'})
out.append('\nSOL per day (4-seed mean, live edges), TEST days:'); out.append(dl.loc[TEST[0]:TEST[1]].round(2).to_string())
open(f'{W}/report.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
pd.concat(curves).to_parquet(f'{W}/curves_s1.parquet')
import subprocess
subprocess.run(['/root/.hermes/venvs/img/bin/python', '-c', f'''
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = pd.read_parquet("{W}/curves_s1.parquet"); N = {NAME!r}
fig, ax = plt.subplots(figsize=(11, 5.5))
for k in C.index.get_level_values(0).unique():
    x = C.loc[k]; ax.plot(pd.to_datetime(x.ts, unit="s"), x.c, label=N[k], lw=2.6 if k == "ALL" else 1.3, c="k" if k == "ALL" else None)
ax.axvline(pd.Timestamp("2026-11-17"), ls="--", c="gray"); ax.set_ylabel("cumulative SOL"); ax.grid(alpha=.3); ax.legend(fontsize=8)
ax.set_title("F1 trained on the last N days vs all history (seed 1, simulated, live rule, max 5 open)")
fig.tight_layout(); fig.savefig("/root/.hermes/cache/scratch/clf/pnl_window.png", dpi=110)
'''], check=True)
print('chart /root/.hermes/cache/scratch/clf/pnl_window.png')
