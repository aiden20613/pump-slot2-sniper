"""18 Nov drop of base/template/shape/copy (paper1 picks, with crash pause = paper rule, flat 0.05): existing fixes.
A as is | B factory veto (OLD detector, same seed) P>=0.3 / 0.2 | C own-rug brake: k of last n closed picks rugged
(ret<-0.4, visible at ts+2+secs) -> no buys W min | B+C. 4 seeds; pass rule vs A."""
import pandas as pd, numpy as np, glob, collections
R = '/root/aiden-bot/research'
P = pd.read_parquet(f'{R}/paper1/picks_final.parquet')
P = P[(P.pause == 1) & P.model.isin(['base', 'template', 'shape', 'copy', 'ens', 'fp'])].copy()
sec = {}
for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-1*.parquet')):
    L = pd.read_parquet(f, columns=['mint', 'secs']); sec.update(zip(L.mint, L.secs))
P['secs'] = P.mint.map(sec).fillna(120)
det = {}
for f in glob.glob(f'{R}/link_f1fac/cache/det/OLD_s*.parquet'):
    s = int(f.split('_s')[1].split('_')[0]); d = pd.read_parquet(f, columns=['mint', 'p'])
    det.setdefault(s, {}).update(zip(d.mint, d.p))
P['facp'] = [det.get(s, {}).get(m, np.nan) for s, m in zip(P.seed, P.mint)]
print('fac P coverage', round(P.facp.notna().mean(), 3))
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01')}
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
def brake(g, k, n, w):
    keep = []; hist = []; until = 0
    for ts, r, sc in zip(g.ts.values, g.ret.values, g.secs.values):
        vis = [x for x in hist if x[0] <= ts]
        last = [x[1] for x in sorted(vis)[-n:]]
        if len(last) == n and sum(x < -0.4 for x in last) >= k and ts < max(x[0] for x in sorted(vis)[-n:]) + w * 60:
            keep.append(False)
        else:
            keep.append(True)
        hist.append((ts + 2 + sc, r))
        # only bought coins count as our own results
        if not keep[-1]: hist.pop()
    return np.array(keep)
V = {'A as is': lambda g: np.ones(len(g), bool),
     'B veto P>=0.3': lambda g: ~(g.facp.values >= 0.3),
     'B veto P>=0.2': lambda g: ~(g.facp.values >= 0.2),
     'C brake 3/5 30m': lambda g: brake(g, 3, 5, 30),
     'C brake 2/3 15m': lambda g: brake(g, 2, 3, 15),
     'B0.3+C 3/5': lambda g: ~(g.facp.values >= 0.3) & brake(g, 3, 5, 30)}
rows = []
for (m, s), g in P.sort_values('ts').groupby(['model', 'seed']):
    for v, fn in V.items():
        k = fn(g); h = g[k]
        r = dict(model=m, seed=s, var=v, nov18=h[h.day == '2026-11-18'].pnl.sum())
        for p, (a, b) in PER.items():
            x = h[(h.day >= a) & (h.day <= b)]; r[p] = x.pnl.sum(); r[p + '_dd'] = dd(x.pnl.values)
        rows.append(r)
D = pd.DataFrame(rows); D.to_csv(f'{R}/nov18/fix_test.csv', index=False)
base = D[D['var'] == 'A as is'].set_index(['model', 'seed'])
for m in ['base', 'template', 'shape', 'copy', 'ens', 'fp']:
    print(f'\n== {m}  (SOL, mean of 4 seeds; dd = worst drop in period)')
    for v in V:
        x = D[(D.model == m) & (D['var'] == v)].set_index('seed')
        b = base.loc[m]
        ok = ((x.TUNE_dd > b.TUNE_dd) & (x.TEST_dd > b.TEST_dd)).sum()
        prof = (x.TUNE + x.TEST).sum() / (b.TUNE + b.TEST).sum() * 100
        print(f"  {v:16s} 18Nov {x.nov18.mean():+.2f} (worst {x.nov18.min():+.2f}) | TUNE {x.TUNE.mean():+.2f} dd {x.TUNE_dd.mean():+.2f}"
              f" | TEST {x.TEST.mean():+.2f} dd {x.TEST_dd.mean():+.2f} | NEW {x.NEW.mean():+.2f} dd {x.NEW_dd.mean():+.2f}"
              f" | pass {ok}/4 profit {prof:.0f}%")
