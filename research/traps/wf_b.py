"""B walk-forward = research/f1fix/wf.py (nightly: trading day D, LAST = D-1, train days < LAST, cut = q98 of LAST scores,
same PARAMS, 300 rounds, seed) on the learner-built matrix cache/XB.npy (146 V1F inputs ++ 7 wallet own-PnL inputs).
Task queue: tasks file lines 'VAR SEED DAY'; workers claim with O_EXCL lock files. VAR: V1F (146) | B (153).
usage: wf_b.py TASKFILE   env NT threads"""
import json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
C = '/root/aiden-bot/research/traps/cache'
fs146 = json.load(open(f'{C}/cols_l.json')); TW = json.load(open(f'{C}/cols_tw.json'))
VAR = {'V1F': fs146, 'B': fs146 + TW}
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
t00 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t00:6.0f}s] {m}', flush=True)
Xm = np.load(f'{C}/XB.npy', mmap_mode='r')
Mk = pd.read_parquet(f'{C}/ML.parquet', columns=['mint', 'day', 'ret'])
y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1); mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy(); days = sorted(set(day))
os.makedirs(f'{C}/scores', exist_ok=True); os.makedirs(f'{C}/lock', exist_ok=True)
for line in open(sys.argv[1]):
    if not line.strip(): continue
    var, k, D = line.split(); k = int(k)
    out = f'{C}/scores/{var}_s{k}_{D}.parquet'
    if os.path.exists(out): continue
    try: os.close(os.open(f'{C}/lock/{var}_s{k}_{D}', os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    fs = VAR[var]; cols = np.arange(len(fs))
    last = days[days.index(D) - 1]
    itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
    t1 = time.time()
    A = np.ascontiguousarray(np.asarray(Xm[itr[0]:itr[-1] + 1])[:, :len(fs)]) if (np.diff(itr) == 1).all() else np.asarray(Xm[itr])[:, :len(fs)]
    ds = lgb.Dataset(A, y[itr], feature_name=fs, free_raw_data=True); del A
    m = lgb.train({**PARAMS, 'seed': k}, ds, num_boost_round=300); del ds
    pc = m.predict(np.asarray(Xm[icu])[:, :len(fs)]); pt = m.predict(np.asarray(Xm[ite])[:, :len(fs)])
    cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
    pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    if var == 'B' and k == 1 and D in ('2026-11-17', '2026-12-03'):
        imp = pd.Series(m.feature_importance('gain'), index=fs); (imp / imp.sum()).sort_values(ascending=False).to_csv(f'{C}/imp_B_s1_{D}.csv')
    log(f'{var} {k} {D}: train {len(itr)} rows, {time.time()-t1:.0f}s, cut {cut:.5f}, picks {(pt >= cut).sum()}')
log('done')
