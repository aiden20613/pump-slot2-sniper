"""BUYSEQ walk-forward, any feature variant (Aiden 5 Dec: no-V1F-score variants). Same as wf_bs.py (nightly: trading day D,
LAST = D-1, train on sampled rows of days 23 Oct .. < LAST, y = clip(ret,-1,1), V1F PARAMS, 300 rounds, seed k) but:
 VAR = BS (V1F score + margin, = wf_bs.py) | NS (no V1F score: 46 slot-state inputs + detector P + gate signs + 4 raw V1F
 slot-1 inputs) | NSC (+ clean model C_DP30 score/margin) | NSCS (+ clean + factory specialist on gated coins) | NSAC (+ rwfix A+C).
Training sample memory-mapped (cache/AF.npy etc.) so 8 workers share it.
Task lines 'VAR SEED DAY'. -> cache/scores/<VAR>_s<k>_<D>.parquet, cache/imp/<VAR>_s<k>_<D>.csv
usage: wf2.py TASKFILE WORKER_ID   env NT threads"""
import os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/buyseq'); from bs import *
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))
WID = int(sys.argv[2]); t00 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t00:6.0f}s] {m}', flush=True)
for d in ('scores', 'lock', 'imp'): os.makedirs(f'{S}/{d}', exist_ok=True)
NEED = ['mid'] + NS_STATIC + [f'{a}{s}' for a in ('s', 'cut', 'cl_s', 'cl_m', 'sp_s', 'sp_m', 'ac_s', 'ac_m') for s in (1, 2, 3, 4)]
ST2 = load_static2(NEED).set_index('mid')
AF = np.load(f'{S}/AF.npy', mmap_mode='r'); aday = np.load(f'{S}/aday.npy'); y = np.load(f'{S}/ay.npy'); amid = np.load(f'{S}/amid.npy')
AS = {}
def tasks():
    while True:
        got = False
        for line in open(sys.argv[1]):
            if not line.strip() or line.startswith('#'): continue
            v, k, D = line.split()
            if os.path.exists(f'{S}/scores/{v}_s{k}_{D}.parquet') or os.path.exists(f'{S}/lock/{v}_s{k}_{D}'): continue
            got = True; yield line; break
        if not got:
            if os.path.exists(f'{S}/STOP'): return
            time.sleep(20)
for line in tasks():
    v, k, D = line.split(); k = int(k)
    out = f'{S}/scores/{v}_s{k}_{D}.parquet'
    try: os.close(os.open(f'{S}/lock/{v}_s{k}_{D}', os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    last = DAYS_ALL[DAYS_ALL.index(D) - 1]; cols = xcols(v)
    if (v, k) not in AS:
        AS.clear(); AS[(v, k)] = attach_v(pd.DataFrame({'mid': amid}), ST2, k, v)[VSTATIC[v]].to_numpy(np.float32)
    t1 = time.time()
    itr = np.nonzero(aday < DAYS_ALL.index(last))[0]
    X = np.hstack([AF[:itr[-1] + 1][itr] if len(itr) else AF[:0], AS[(v, k)][itr]])
    m = lgb.train({**PARAMS, 'seed': k}, lgb.Dataset(X, y[itr], feature_name=cols, free_raw_data=True), num_boost_round=300); del X
    res = []
    for which, d in (('D', D), ('L', last)):
        R = attach_v(load_day(d), ST2, k, v)
        s = m.predict(R[cols].to_numpy(np.float32))
        res.append(pd.DataFrame({'mid': R.mid.to_numpy(np.int32), 'k': R.k.to_numpy(np.int8), 's': s.astype(np.float32), 'which': which}))
    pd.concat(res).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    pd.DataFrame({'f': cols, 'gain': m.feature_importance('gain')}).to_csv(f'{S}/imp/{v}_s{k}_{D}.csv', index=False)
    log(f'{v} seed {k} {D}: train {len(itr)} rows, {time.time()-t1:.0f}s')
log('done')
