"""Walk-forward FACTORY DETECTOR P (own copy of the det.py convention, seed 1): LightGBM binary, target = rug-label factory
(pipeline-fac labels fac), trained on BUSY launches (s_rsr_sol >= 8) of days < D-1, inputs = the 146 V1F inputs (they hold the 31
factory-history inputs of the production detector; no F1 score input), predicts every launch of trading day D (30 Oct - 4 Dec).
Checked against research/fac2 OLD_s1 production-style P (30 Oct - 1 Dec): rank corr + same 0.2 decisions.
-> cache/det_s1.parquet (mint, day, p)
"""
import json, os, time, numpy as np, pandas as pd, lightgbm as lgb
T = '/root/aiden-bot/research/traps/cache'; C = '/root/aiden-bot/research/facgate/cache'
fs = json.load(open(f'{T}/cols_l.json'))
PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2, seed=1)
X = np.load(f'{T}/XL.npy', mmap_mode='r'); M = pd.read_parquet(f'{T}/ML.parquet', columns=['mint', 'day'])
X4 = np.load(f'{T}/X1204.npy')[:, :len(fs)]; M4 = pd.read_parquet(f'{T}/M1204.parquet')
L = pd.read_parquet('/root/aiden-bot/pipeline-fac/cache/labels.parquet', columns=['mint', 'fac']).drop_duplicates('mint').set_index('mint')
y = M.mint.map(L.fac).fillna(0).to_numpy()
srs = np.asarray(X[:, fs.index('s_rsr_sol')]); day = M.day.to_numpy()
busy = np.nonzero(srs >= 8)[0]; Xb = np.asarray(X[busy]); yb = y[busy]; db = day[busy]
print('busy rows', len(busy), 'fac share', yb.mean(), flush=True)
days = sorted(set(day)) + ['2026-12-04']; out = []
for D in pd.date_range('2026-10-30', '2026-12-04').strftime('%Y-%m-%d'):
    last = days[days.index(D) - 1]; t1 = time.time()
    tr = db < last
    m = lgb.train(PARAMS, lgb.Dataset(Xb[tr], yb[tr], feature_name=fs), num_boost_round=300)
    if D == '2026-12-04': p = m.predict(X4); mm = M4.mint.to_numpy()
    else:
        i = np.nonzero(day == D)[0]; p = m.predict(np.asarray(X[i])); mm = M.mint.to_numpy()[i]
    out.append(pd.DataFrame({'mint': mm, 'day': D, 'p': p}))
    print(D, f'{time.time()-t1:.0f}s', 'P>=0.2 share', (p >= 0.2).mean(), flush=True)
P = pd.concat(out); P.to_parquet(f'{C}/det_s1.parquet', index=False)
O = pd.read_parquet('/root/aiden-bot/research/fac2/cache/det/OLD_s1.parquet', columns=['mint', 'p']).rename(columns={'p': 'p_old'})
J = P.merge(O, on='mint'); print('vs fac2 OLD_s1: rows', len(J), 'spearman', J[['p', 'p_old']].corr('spearman').iloc[0, 1],
                                  'same 0.2 decision', ((J.p >= 0.2) == (J.p_old >= 0.2)).mean())
