"""Expected nb_* inputs for the Rust test (facmodel.rs nb_inputs_match_build_new): build_new.py's code on tiny launches."""
import numpy as np, pandas as pd
def rnd(a, fee):
    v = a * fee; k = np.maximum(np.round(v / 0.5), 1) * 0.5
    return (a >= 0.9) & (np.abs(v - k) / k < 0.003)
# launches: (dev, [(user, sol, iscr)...])
cases = [
    (3.45679, [('C', 3.45679, True), ('a', 0.5, False), ('b', 1.2, False), ('a', 0.73, False), ('c', 9.876, False)]),
    (0.0, [('a', 20.0, False), ('b', 0.3, False)]),
    (1.975308642, [('C', 1.975308642, True)]),
    (0.25, []),
    (10.0, [('C', 10.0, True), ('C', 0.1, True), ('x', 0.987654, False), ('y', 2.469136, False), ('x', 0.1, False)]),
]
rows = []
for mid, (dev, tr) in enumerate(cases):
    for u, s, c in tr: rows.append((mid, u, s, c))
TR = pd.DataFrame(rows, columns=['mid', 'user', 'sol', 'iscr'])
n = len(cases)
F = pd.DataFrame(index=pd.Index(np.arange(n), name='mid'))
dev = np.array([c[0] for c in cases], float)
per = TR.groupby(['mid', 'user'], sort=False).agg(sol=('sol', 'sum'), iscr=('iscr', 'max')).reset_index()
tot = per.groupby('mid').sol.sum()
per['sh'] = per.sol / per.mid.map(tot)
F['nb_top_share'] = per.groupby('mid').sh.max()
F['nb_hhi'] = (per.sh ** 2).groupby(per.mid).sum()
F['nb_n_w'] = per.groupby('mid').size()
nc = per[~per.iscr]
nct = nc.groupby('mid').sol.sum()
F['nb_top_nc_sol'] = nc.groupby('mid').sol.max()
F['nb_top_nc_share'] = F.nb_top_nc_sol / nct.reindex(F.index)
F['nb_nc_ge1'] = nc[nc.sol >= 1].groupby('mid').size()
F.loc[F.nb_n_w.notna(), 'nb_nc_ge1'] = F.nb_nc_ge1.fillna(0)
F['nb_big1'] = ((F.nb_top_nc_sol >= 10) & (F.nb_top_nc_share >= 0.6)).astype(float)
TRn = TR[~TR.iscr]
F['nb_rnd_nc'] = pd.Series(rnd(TRn.sol.to_numpy(float), 1.0125).astype(float), index=TRn.index).groupby(TRn.mid.to_numpy()).sum()
F.loc[F.nb_n_w.notna(), 'nb_rnd_nc'] = F.nb_rnd_nc.fillna(0)
oth = nct.reindex(F.index).fillna(0).to_numpy()
F['nb_dev_share'] = np.where(dev + oth > 0, dev / np.maximum(dev + oth, 1e-12), np.nan)
F['nb_dev_rnd'] = rnd(dev, 1.0125).astype(float)
F['nb_dev_rndraw'] = rnd(dev, 1.0).astype(float)
cols = ['nb_dev_share', 'nb_dev_rnd', 'nb_dev_rndraw', 'nb_top_share', 'nb_hhi', 'nb_top_nc_sol', 'nb_top_nc_share', 'nb_nc_ge1', 'nb_big1', 'nb_rnd_nc', 'nb_n_w']
for i in range(n):
    print('[' + ', '.join('f64::NAN' if np.isnan(v) else repr(float(v)) for v in F.loc[i, cols]) + '],')
print('round keys', [float(np.round(x, 3)) for x in (3.45679, 1.9755, 2.0005, 0.0015)])
