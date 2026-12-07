"""4 Dec (partial) nightly models: train on XB rows of days < 3 Dec (= LAST), cut = q98 on 3 Dec rows, score the 4 Dec rows
rebuilt from the live replay (X1204.npy). Same PARAMS as wf_b.py.  usage: wf_1204.py VAR:SEED [VAR:SEED ...]"""
import json, os, sys, time, numpy as np, pandas as pd, lightgbm as lgb
C = '/root/aiden-bot/research/traps/cache'
fs146 = json.load(open(f'{C}/cols_l.json')); TW = json.load(open(f'{C}/cols_tw.json'))
VAR = {'V1F': fs146, 'B': fs146 + TW}
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
Xm = np.load(f'{C}/XB.npy', mmap_mode='r'); Mk = pd.read_parquet(f'{C}/ML.parquet', columns=['mint', 'day', 'ret'])
y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1); day = Mk.day.to_numpy()
X4 = np.load(f'{C}/X1204.npy'); M4 = pd.read_parquet(f'{C}/M1204.parquet')
LAST = '2026-12-03'; itr = np.nonzero(day < LAST)[0]; icu = np.nonzero(day == LAST)[0]
for a in sys.argv[1:]:
    var, k = a.split(':'); k = int(k); out = f'{C}/scores/{var}_s{k}_2026-12-04.parquet'
    if os.path.exists(out): continue
    fs = VAR[var]; nf = len(fs); t1 = time.time()
    ds = lgb.Dataset(np.ascontiguousarray(np.asarray(Xm[itr[0]:itr[-1] + 1])[:, :nf]), y[itr], feature_name=fs, free_raw_data=True)
    m = lgb.train({**PARAMS, 'seed': k}, ds, num_boost_round=300); del ds
    pc = m.predict(np.asarray(Xm[icu])[:, :nf]); pt = m.predict(X4[:, :nf])
    cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
    pd.DataFrame({'mint': M4.mint, 'day': '2026-12-04', 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out)
    if var == 'V1F' and k == 1: print('V1F s1 vs live replay cut', cut, pd.read_parquet(f'{C}/scores/V1F_s1_2026-12-04.parquet').cut.iloc[0])
    print(var, k, f'{time.time()-t1:.0f}s cut {cut:.5f} picks {(pt >= cut).sum()}', flush=True)
