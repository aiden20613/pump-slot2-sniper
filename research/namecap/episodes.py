"""Factory episodes (most baseline buys of one folded name within 1 h, 4-seed mean) + size-scaled baseline reference."""
import numpy as np, pandas as pd
O = '/root/.hermes/cache/scratch/namecap'
T = pd.read_parquet(f'{O}/trades.parquet')
SHOW = ['D baseline', 'B nodouble R1', 'C cap5/30m name + R1', 'A cap5/30m name', 'A cap2/60m name', 'C cap2/60m name + R1']
B = T[(T.variant == 'D baseline') & (T.k_nm != '')]
ep = []
for k, g in B.groupby('k_nm'):
    if len(g) < 20: continue
    t = np.sort(g.ts.to_numpy()); j = np.searchsorted(t, t + 3600, 'right'); i = int(np.argmax(j - np.arange(len(t))))
    ep.append(dict(k_nm=k, t0=int(t[i]), n4=(j[i] - i) / 4))
E = pd.DataFrame(ep).sort_values('n4', ascending=False)
E['day'] = pd.to_datetime(E.t0, unit='s', utc=True).dt.strftime('%m-%d %H:%M')
out = []
import sys
sel = E.head(10) if 'loss' not in sys.argv else E[E.n4 >= 5]
for _, e in sel.iterrows():
    r = dict(name=e.k_nm, start_utc=e.day, base_buys=e.n4)
    W = T[(T.k_nm == e.k_nm) & (T.ts >= e.t0) & (T.ts <= e.t0 + 3600)]
    bw = W[W.variant == 'D baseline']
    r['rugs'] = (bw.ret < -0.4).sum() / 4; r['mean_ret_pct'] = bw.ret.mean() * 100
    for v in SHOW:
        x = W[W.variant == v]; r[f'{v} SOL'] = x.sol.sum() / 4; r[f'{v} buys'] = x.bought.sum() / 4
    out.append(r)
X = pd.DataFrame(out)
if 'loss' in sys.argv:
    X = X.sort_values('D baseline SOL').head(8); X.to_csv(f'{O}/episodes_losing.csv', index=False)
    print(f'{len(sel)} episodes with >=5 buys/1h (4-seed mean); summed SOL per variant over all of them:')
    print(pd.DataFrame(out)[[c for c in pd.DataFrame(out).columns if c.endswith('SOL')]].sum().round(3).to_string())
else:
    X.to_csv(f'{O}/episodes.csv', index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
print(X.round(3).to_string())
# MANTLE presence
print('MANTLE rows in picks:', (T[T.variant == 'D baseline'].k_nm == 'mantle').sum())

# size-scaled baseline: same picks, all sizes x k, to compare against B (same SOL/day)
def stats(sol, day, per):
    c = np.cumsum(sol); dd = (c - np.maximum.accumulate(np.maximum(c, 0))).min()
    return sol.sum() / day.nunique(), min(dd, 0)
for k in (0.85, 0.87, 0.9):
    res = {}
    for per, (a, b) in (('TUNE', ('2026-10-30', '2026-11-16')), ('TEST', ('2026-11-17', '2026-11-25'))):
        v = []
        for s in range(1, 5):
            x = B0 = T[(T.variant == 'D baseline') & (T.seed == s) & (T.day >= a) & (T.day <= b)].sort_values('ts', kind='stable')
            sol = k * x['size'].to_numpy() * (x.ret.to_numpy() + 0.006) - 0.0006
            v.append(stats(sol, x.day, per))
        res[per] = np.mean(v, axis=0).round(3).tolist()
    print(f'baseline x{k}: TUNE sol/day,dd {res["TUNE"]}  TEST {res["TEST"]}')
