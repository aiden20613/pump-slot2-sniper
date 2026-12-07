"""BUYSEQ walk-forward (nightly like V1F): trading day D, LAST = D-1, train on sampled rows of days 23 Oct .. < LAST
(cache/train_sample.parquet), LightGBM regression y = clip(ret,-1,1), V1F PARAMS, 300 rounds, seed k.
Scores ALL rows (every k) of D and of LAST (for the line). -> cache/scores/BS_s<k>_<D>.parquet (mid, k, s, which D/L),
cache/imp/BS_s<k>_<D>.csv (gain). Task queue 'SEED DAY' lines, O_EXCL lock files, re-read the file after every claim.
usage: wf_bs.py TASKFILE WORKER_ID   env NT threads (<= 2)"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/buyseq'); from bs import *
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
WID = int(sys.argv[2]); t00 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t00:6.0f}s] {m}', flush=True)
os.makedirs(f'{S}/scores', exist_ok=True); os.makedirs(f'{S}/lock', exist_ok=True); os.makedirs(f'{S}/imp', exist_ok=True)
ST = load_static()
A = pd.read_parquet(f'{S}/train_sample.parquet', columns=['mid', 'day', 'ret'] + FEATS)
aday = pd.Categorical(A.day, categories=DAYS_ALL).codes.astype(np.int16)
y = np.clip(A.ret.to_numpy(np.float64), -1, 1)
AF = np.empty((len(A), len(FEATS)), np.float32)
for i, c in enumerate(FEATS): AF[:, i] = A[c].to_numpy(np.float32)
A = A[['mid']].copy()
AS = {}
def tasks():
    while True:
        got = False
        for line in open(sys.argv[1]):
            if not line.strip() or line.startswith('#'): continue
            k, D = line.split()
            if os.path.exists(f'{S}/scores/BS_s{k}_{D}.parquet') or os.path.exists(f'{S}/lock/BS_s{k}_{D}'): continue
            got = True; yield line; break
        if not got:
            if os.path.exists(f'{S}/STOP'): return
            time.sleep(30)
for line in tasks():
    k, D = line.split(); k = int(k)
    out = f'{S}/scores/BS_s{k}_{D}.parquet'
    try: os.close(os.open(f'{S}/lock/BS_s{k}_{D}', os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    last = DAYS_ALL[DAYS_ALL.index(D) - 1]
    if k not in AS: AS.clear(); AS[k] = attach(A[['mid']].copy(), ST, k)[STATIC].to_numpy(np.float32)
    t1 = time.time()
    itr = np.nonzero(aday < DAYS_ALL.index(last))[0]
    X = np.hstack([AF[itr], AS[k][itr]])
    m = lgb.train({**PARAMS, 'seed': k}, lgb.Dataset(X, y[itr], feature_name=X_COLS, free_raw_data=True), num_boost_round=300); del X
    res = []
    for which, d in (('D', D), ('L', last)):
        R = attach(load_day(d), ST, k)
        s = m.predict(R[X_COLS].to_numpy(np.float32))
        res.append(pd.DataFrame({'mid': R.mid.to_numpy(np.int32), 'k': R.k.to_numpy(np.int8), 's': s.astype(np.float32), 'which': which}))
    pd.concat(res).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    pd.DataFrame({'f': X_COLS, 'gain': m.feature_importance('gain')}).to_csv(f'{S}/imp/BS_s{k}_{D}.csv', index=False)
    log(f'seed {k} {D}: train {len(itr)} rows, {time.time()-t1:.0f}s')
log('done')
