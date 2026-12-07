"""Factory detector P walk-forward (facgate/det.py convention: LightGBM binary, target = rug-label factory, BUSY launches
s_rsr_sol >= 8 of days < LAST, 146 V1F inputs, seed 1, 300 rounds) - saves each day's model (cache/models/<SER>_s1_<D>.txt).
  S_DET = SOL-trained on the SOL research matrix (traps XL + pipeline-fac labels) = facgate det_s1 (parity: P on SOL rows)
  N_DET = trained on our NON-SOL busy rows (our labels), P_DET = pooled SOL + non-SOL rows of our universe.
Then predicts P for every row of our universe (XA) for its trading day -> cache/det_<SER>.parquet (mint, day, p)."""
import json, os, sys, time, numpy as np, pandas as pd, lightgbm as lgb
NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'; T = '/root/aiden-bot/research/traps/cache'
fs = json.load(open(f'{T}/cols_l.json'))
PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)), seed=1)
SER = sys.argv[1]
DAYS = pd.date_range('2026-10-30', '2026-11-29').strftime('%Y-%m-%d').tolist()
ca = json.load(open(f'{C}/cols_a.json')); ia = [ca.index(c) for c in fs]
XA = np.load(f'{C}/XA.npy', mmap_mode='r'); MA = pd.read_parquet(f'{C}/MA.parquet', columns=['mint', 'day', 'nonsol'])
if SER == 'S_DET':
    X = np.load(f'{T}/XL.npy', mmap_mode='r'); M = pd.read_parquet(f'{T}/ML.parquet', columns=['mint', 'day'])
    L = pd.read_parquet('/root/aiden-bot/pipeline-fac/cache/labels.parquet', columns=['mint', 'fac']).drop_duplicates('mint').set_index('mint')
    base = np.ones(len(M), bool); get = lambda i: np.asarray(X[i])
else:
    M = MA; L = pd.read_parquet(f'{C}/labels.parquet', columns=['mint', 'fac']).drop_duplicates('mint').set_index('mint')
    base = M.nonsol.to_numpy(bool) if SER == 'N_DET' else np.ones(len(M), bool); get = lambda i: np.asarray(XA[i])[:, ia]
y = M.mint.map(L.fac).fillna(0).to_numpy()
srs = np.asarray(XA[:, ca.index('s_rsr_sol')]) if SER != 'S_DET' else np.asarray(X[:, fs.index('s_rsr_sol')])
day = M.day.to_numpy()
busy = np.nonzero((srs >= 8) & base)[0]; Xb = get(busy); yb = y[busy]; db = day[busy]
print(SER, 'busy rows', len(busy), 'fac share', yb.mean(), flush=True)
dA = MA.day.to_numpy(); out = []
for D in DAYS:
    last = (pd.Timestamp(D) - pd.Timedelta(days=1)).strftime('%Y-%m-%d'); t1 = time.time()
    tr = db < last
    f = f'{C}/models/{SER}_s1_{D}.txt'
    if os.path.exists(f): m = lgb.Booster(model_file=f)
    else:
        m = lgb.train(PARAMS, lgb.Dataset(Xb[tr], yb[tr], feature_name=fs), num_boost_round=300); m.save_model(f)
    i = np.nonzero(dA == D)[0]; p = m.predict(np.asarray(XA[i])[:, ia])
    out.append(pd.DataFrame({'mint': MA.mint.to_numpy()[i], 'day': D, 'p': p, 'nonsol': MA.nonsol.to_numpy()[i]}))
    if SER == 'S_DET' and D in ('2026-11-20', '2026-11-24'):
        j = np.nonzero(day == D)[0]; ps = m.predict(np.asarray(X[j]))
        R = pd.read_parquet('/root/aiden-bot/research/facgate/cache/det_s1.parquet'); R = R[R.day == D].set_index('mint').p
        dd = np.abs(ps - R.reindex(M.mint.to_numpy()[j]).to_numpy())
        print(f'PARITY S_DET {D}: SOL rows {len(j)} max|p - facgate det_s1| {np.nanmax(dd):.2e} share < 1e-9 {np.mean(dd < 1e-9):.5f} '
              f'same 0.2 decision {np.mean((ps >= 0.2) == (R.reindex(M.mint.to_numpy()[j]).to_numpy() >= 0.2)):.5f}', flush=True)
    print(D, f'{time.time()-t1:.0f}s', 'train', int(tr.sum()), 'nonSOL P>=0.2 share', round(float((p[out[-1].nonsol.to_numpy()] >= 0.2).mean()), 4),
          'SOL', round(float((p[~out[-1].nonsol.to_numpy()] >= 0.2).mean()), 4), flush=True)
pd.concat(out).to_parquet(f'{C}/det_{SER}.parquet', index=False)
