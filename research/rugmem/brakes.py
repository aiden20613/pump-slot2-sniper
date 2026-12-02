# Brake test: on top of each option's picks, simulate a brake that pauses buys for W minutes when
#   own  : k of the bot's last n BOUGHT coins rugged (rug visible at its exit time), or
#   mkt  : the rug share of all launches whose result became visible in the last 15 min >= x (needs >= 20 of them).
# Causal: only results visible before the decision count. 0.05 SOL/buy, 4 seeds. Periods: ALL, RECENT (Nov 17-22),
# TODAY (Nov 23 ET until the export end), DROP (Nov 23 14:27 ET .. export end).
import pandas as pd, numpy as np, datetime as dt, json, itertools
from zoneinfo import ZoneInfo
ET = ZoneInfo('America/New_York')
R = '/root/aiden-bot/research/rugmem'
P = pd.read_parquet(f'{R}/picks_all.parquet')
F = pd.read_parquet(f'{R}/feats.parquet', columns=['mint', 'ts', 'ret', 'secs', 'gap'])
F = F[~F.gap.fillna(False) & F.ret.notna()]
P = P.merge(F[['mint', 'secs']].drop_duplicates('mint'), on='mint', how='left')
P['sol'] = 0.05 * (P.ret + 0.006) - 0.0006
P['vis'] = P.ts + 2 + P.secs.fillna(120)
# market rug share over results visible in the last 15 min
V = F.assign(vis=F.ts + 2 + F.secs.fillna(120), rug=(F.ret < -0.4).astype(int)).sort_values('vis')
vt = V.vis.to_numpy(); cr = np.concatenate([[0], np.cumsum(V.rug.to_numpy())])
def mkt_share(t, win=900):
    i, j = np.searchsorted(vt, t - win), np.searchsorted(vt, t)
    n = j - i
    return (cr[j] - cr[i]) / n if n >= 20 else 0.0
P['mkt15'] = [mkt_share(t) for t in P.ts.to_numpy()]
t_end = F.ts.max()
T_TODAY = dt.datetime(2026, 11, 23, 0, 0, tzinfo=ET).timestamp(); T_DROP = dt.datetime(2026, 11, 23, 14, 27, tzinfo=ET).timestamp()
def periods(d):
    return {'ALL': d, 'RECENT': d[(d.day >= '2026-11-17') & (d.day <= '2026-11-22')], 'TODAY': d[d.ts >= T_TODAY], 'DROP': d[d.ts >= T_DROP]}
def brake(d, kind, a, b, w):
    """returns mask of kept picks (d sorted by ts)."""
    import heapq, collections
    keep = np.ones(len(d), bool); until = -1.0
    pend = []                                   # heap of (vis time, rug) of bought coins not yet visible
    done = collections.deque(maxlen=max(b, 1))  # last b visible results (in visibility order)
    ts, vis, ret, mk = d.ts.to_numpy(), d.vis.to_numpy(), d.ret.to_numpy(), d.mkt15.to_numpy()
    for i in range(len(d)):
        t = ts[i]
        while pend and pend[0][0] < t:
            done.append(heapq.heappop(pend)[1])
        if t < until:
            keep[i] = False; continue
        if kind == 'own' and len(done) == b and sum(done) >= a:
            until = t + w * 60; keep[i] = False; done.clear(); continue
        if kind == 'mkt' and mk[i] >= a:
            until = t + w * 60; keep[i] = False; continue
        heapq.heappush(pend, (vis[i], bool(ret[i] < -0.4)))
    return keep
BRAKES = [('none', None, 0, 0, 0)]
for (a, b), w in itertools.product([(3, 5), (2, 3), (4, 6)], [15, 30, 60]):
    BRAKES.append((f'own {a} of last {b} rugged -> {w} min', 'own', a, b, w))
for x, w in itertools.product([0.10, 0.15, 0.20], [15, 30, 60]):
    BRAKES.append((f'market rug share 15m >= {int(x*100)}% -> {w} min', 'mkt', x, 0, w))
rows = []
for opt in ['base', 'base+C10', 'F1', 'F1+C10']:
    for name, kind, a, b, w in BRAKES:
        for seed, d in P[P.option == opt].sort_values('ts').groupby('seed'):
            k = d[brake(d, kind, a, b, w)] if kind else d
            for per, x in periods(k).items():
                if not len(x):
                    rows.append(dict(option=opt, brake=name, seed=seed, period=per, n=0, sol=0.0, dd=0.0)); continue
                c = x.sol.cumsum()
                nd = max(1, x.day.nunique()) if per in ('ALL', 'RECENT') else 1
                rows.append(dict(option=opt, brake=name, seed=seed, period=per, n=len(x), sol=x.sol.sum() / nd, dd=(c - c.cummax()).min(),
                                 rug=(x.ret < -0.4).mean()))
G = pd.DataFrame(rows).groupby(['option', 'brake', 'period']).agg(n=('n', 'mean'), sol=('sol', 'mean'), dd=('dd', 'mean'), dd_worst=('dd', 'min'), rug=('rug', 'mean')).reset_index()
G.to_csv(f'{R}/brakes_grid.csv', index=False)
W = G.pivot_table(index=['option', 'brake'], columns='period', values=['sol', 'dd'])
W.columns = [f'{a}_{b}' for a, b in W.columns]
cols = ['sol_ALL', 'dd_ALL', 'sol_RECENT', 'dd_RECENT', 'sol_TODAY', 'dd_TODAY', 'sol_DROP', 'dd_DROP']
W = W[[c for c in cols if c in W.columns]].round(3)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print('ALL/RECENT sol = SOL per day; TODAY/DROP sol = total SOL in that window; dd = max drawdown (mean of 4 seeds)')
print('export end', pd.Timestamp(t_end, unit='s', tz='UTC').tz_convert('America/New_York'))
print(W.to_string())
