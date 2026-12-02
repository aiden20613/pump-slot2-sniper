"""Rug-wave option grid on the walk-forward scores (scores/<var>_s<seed>_<day>.parquet, var F1 / F1M).

Option = model x weather x burst:
  model   F1 (live) | F1M (F1 + 8 market inputs, mkt.py)
  weather none | bar<theta> (crash30 >= theta -> need the q99 cutoff) | half<theta> (crash30 >= theta -> size x0.5)
  burst   none | any<N> (skip if a launch with the same folded name OR symbol was created in the last N min)
               | own<N> (skip if the bot already BOUGHT a coin with the same folded name or symbol in the last N min)
Sizing: flat 0.05, and tiers (0.0425 x [0.5,1,1,1,2] by margin = s - q98 cut, edges EDGES, searchsorted 'left').
P&L per buy at size s: s*(ret+0.006) - 0.0006. DD from 0 on the cumulative path (in ts order).
Outputs (scratch/rugwave): grid_runs.csv (per seed), grid.csv (seed mean, sorted), per_day.csv, crash.csv, cum_tiers.parquet
"""
import glob, os, re, itertools, json
import numpy as np, pandas as pd
R = '/root/aiden-bot/research/rugwave'; O = '/root/.hermes/cache/scratch/rugwave'
os.makedirs(O, exist_ok=True)
EDGES = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MULT = np.array([0.5, 1, 1, 1, 2])
THETAS = (0.04, 0.054, 0.07); NS = (2, 5, 10)
TUNE = ('2026-10-30', '2026-11-16'); TEST = ('2026-11-17', '2026-11-25')
DAYS = ['2026-11-%02d' % d for d in range(20, 26)]
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1,2,3,4').split(',')]

X = pd.read_parquet(f'{R}/feats.parquet', columns=['mint', 'ts', 'recreated', 'ret', 'secs', 'crash30', 'k_nm', 'k_sy'])
X = X[~X.recreated].drop(columns='recreated').merge(
    pd.read_parquet(f'{R}/mkt.parquet', columns=['mint'] + [f'{k}_c{n}' for k in ('nm', 'sy') for n in NS]), on='mint')
X = X.set_index('mint')

def load(var, seed):
    fl = sorted(glob.glob(f'{R}/scores/{var}_s{seed}_*.parquet'))
    if len(fl) < 27: return None
    S = pd.concat([pd.read_parquet(f) for f in fl])
    S = S[S.s >= S.cut]                                   # every option buys a subset of the q98 picks
    return S.join(X, on='mint').sort_values(['ts']).reset_index(drop=True)

def own_block(P, keep, N):
    """sequential: skip i if a coin BOUGHT (kept) earlier with the same name/symbol has ts in [ts_i - N min, ts_i]."""
    out = keep.copy(); ts = P.ts.to_numpy(); kn = P.k_nm.to_numpy(object); ks = P.k_sy.to_numpy(object)
    last = {}
    for i in range(len(P)):
        if not out[i]: continue
        hit = False
        for k in (('n', kn[i]), ('s', ks[i])):
            if k[1] and k in last and ts[i] - last[k] <= N * 60: hit = True
        if hit: out[i] = False; continue
        last[('n', kn[i])] = ts[i]; last[('s', ks[i])] = ts[i]
    return out

def path_stats(day, ts, sol, ret, pdays):
    if len(sol) == 0:
        return dict(sol_day=0.0, dd=0.0, worst=0.0, buys_day=0.0, rug_share=np.nan)
    c = np.cumsum(sol); dd = float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min()))
    d = pd.Series(sol).groupby(day).sum().reindex(pdays).fillna(0)
    return dict(sol_day=sol.sum() / len(pdays), dd=dd, worst=float(d.min()), buys_day=len(sol) / len(pdays),
                rug_share=float((ret < -0.4).mean()))

rows, cum, dayrows = [], {}, []
alldays = None
for var in ('F1', 'F1M'):
    for seed in SEEDS:
        P = load(var, seed)
        if P is None: print('missing', var, seed); continue
        alldays = sorted(P.day.unique()) if alldays is None else alldays
        cr = P.crash30.to_numpy(); s = P.s.to_numpy(); c98 = P.cut.to_numpy(); c99 = P.cut99.to_numpy()
        ret = P.ret.to_numpy(); m = s - c98
        tier = 0.0425 * MULT[np.searchsorted(EDGES, m, 'left')]
        W = {'none': (np.ones(len(P), bool), np.ones(len(P)))}
        for th in THETAS:
            W[f'bar{th}'] = (~((cr >= th) & (s < c99)), np.ones(len(P)))
            W[f'half{th}'] = (np.ones(len(P), bool), np.where(cr >= th, 0.5, 1.0))
        for wn, (wk, wf) in W.items():
            B = {'none': wk}
            for N in NS:
                B[f'any{N}'] = wk & ~((P[f'nm_c{N}'].to_numpy() > 0) | (P[f'sy_c{N}'].to_numpy() > 0))
                B[f'own{N}'] = own_block(P, wk, N)
            for bn, keep in B.items():
                opt = ' + '.join(x for x in (var, wn if wn != 'none' else '', bn if bn != 'none' else '') if x)
                K = P[keep]
                for sz, size in (('flat', 0.05 * wf[keep]), ('tiers', tier[keep] * wf[keep])):
                    sol = size * (K.ret.to_numpy() + 0.006) - 0.0006
                    for per, (a, b) in (('TUNE', TUNE), ('TEST', TEST)):
                        msk = ((K.day >= a) & (K.day <= b)).to_numpy()
                        pdays = [d for d in alldays if a <= d <= b]
                        rows.append(dict(option=opt, model=var, weather=wn, burst=bn, sizing=sz, seed=seed, period=per,
                                         **path_stats(K.day.values[msk], K.ts.values[msk], sol[msk], K.ret.values[msk], pdays)))
                    # per day (20-25 Nov): day P&L, intraday DD, buys, rugs
                    for d in DAYS:
                        msk = (K.day == d).to_numpy()
                        st = path_stats(K.day.values[msk], K.ts.values[msk], sol[msk], K.ret.values[msk], [d])
                        dayrows.append(dict(option=opt, sizing=sz, seed=seed, day=d, sol=st['sol_day'], dd=st['dd'],
                                            buys=st['buys_day'], rug_share=st['rug_share']))
                    if sz == 'tiers':
                        cum[(opt, seed)] = pd.Series(sol, index=K.ts.values)
        print('done', var, seed, flush=True)

G = pd.DataFrame(rows); G.to_csv(f'{O}/grid_runs.csv', index=False)
A = G.groupby(['option', 'model', 'weather', 'burst', 'sizing', 'period']).agg(
    seeds=('seed', 'nunique'), sol_day=('sol_day', 'mean'), dd=('dd', 'mean'), dd_worst_seed=('dd', 'min'),
    worst_day=('worst', 'mean'), buys_day=('buys_day', 'mean'), rug_share=('rug_share', 'mean')).reset_index()
W = A.pivot_table(index=['option', 'model', 'weather', 'burst', 'sizing', 'seeds'], columns='period',
                  values=['sol_day', 'dd', 'dd_worst_seed', 'worst_day', 'buys_day', 'rug_share'])
W.columns = [f'{p}_{v}' for v, p in W.columns]; W = W.reset_index()
W = W.sort_values(['sizing', 'TEST_dd', 'TEST_sol_day'], ascending=[True, False, False])
cols = ['option', 'sizing', 'seeds'] + [f'{p}_{v}' for p in ('TEST', 'TUNE') for v in
                                        ('sol_day', 'dd', 'dd_worst_seed', 'worst_day', 'buys_day', 'rug_share')] + ['model', 'weather', 'burst']
W[cols].to_csv(f'{O}/grid.csv', index=False)
D = pd.DataFrame(dayrows).groupby(['option', 'sizing', 'day'])[['sol', 'dd', 'buys', 'rug_share']].mean().reset_index()
D.to_csv(f'{O}/per_day.csv', index=False)
# hourly cumulative (tiers), mean over seeds
hrs = np.arange((X.ts[X.ts >= pd.Timestamp('2026-10-30', tz='UTC').timestamp()].min() // 3600) * 3600,
                (X.ts.max() // 3600 + 2) * 3600, 3600)
C = {}
for opt in set(k[0] for k in cum):
    ser = [cum[(opt, s)].groupby((cum[(opt, s)].index // 3600) * 3600).sum().reindex(hrs).fillna(0).cumsum().values
           for s in SEEDS if (opt, s) in cum]
    C[opt] = np.mean(ser, axis=0)
pd.DataFrame(C, index=hrs).to_parquet(f'{O}/cum_tiers.parquet')
print(W[cols].head(30).round(3).to_string())
