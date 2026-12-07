"""V1F walk-forward scores for 23-29 Oct (burn-in days for the BUYSEQ training set; facgate/ALL starts 30 Oct).
Exact copy of research/facgate/wf.py VAR=ALL (traps/cache/XL.npy 146 inputs, PARAMS, 300 rounds, seed k, trading day D,
LAST = D-1, train days < LAST). -> cache/v1f/ALL_s<k>_<D>.parquet (mint, day, s, which D/L)
usage: v1f_early.py SEED [SEED...]  env NT threads"""
import json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
T = '/root/aiden-bot/research/traps/cache'; O = '/root/aiden-bot/research/buyseq/cache/v1f'
os.makedirs(O, exist_ok=True)
fs = json.load(open(f'{T}/cols_l.json'))
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
Xm = np.load(f'{T}/XL.npy', mmap_mode='r'); Mk = pd.read_parquet(f'{T}/ML.parquet', columns=['mint', 'day', 'ret'])
y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1); mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy(); days = sorted(set(day))
for k in [int(a) for a in sys.argv[1:]]:
    for D in pd.date_range('2026-10-23', '2026-10-29').strftime('%Y-%m-%d'):
        out = f'{O}/ALL_s{k}_{D}.parquet'
        if os.path.exists(out): continue
        last = days[days.index(D) - 1]
        itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
        t1 = time.time()
        A = np.ascontiguousarray(np.asarray(Xm[itr[0]:itr[-1] + 1])) if (np.diff(itr) == 1).all() else np.asarray(Xm[itr])
        m = lgb.train({**PARAMS, 'seed': k}, lgb.Dataset(A, y[itr], feature_name=fs, free_raw_data=True), num_boost_round=300); del A
        pc = m.predict(np.asarray(Xm[icu])); pt = m.predict(np.asarray(Xm[ite]))
        pd.concat([pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'which': 'D'}),
                   pd.DataFrame({'mint': mint[icu], 'day': last, 's': pc, 'which': 'L'})]).to_parquet(out)
        print(f'seed {k} {D}: train {len(itr)} rows {time.time()-t1:.0f}s', flush=True)
