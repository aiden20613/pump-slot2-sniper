"""link_all V1F walk-forward = research/facgate/wf.py rule exactly (nightly: trading day D, LAST = D-1, train on days < LAST,
y = clip(ret,-1,1), same PARAMS, 300 rounds, seed k, NT=2), on scratch/link_all/V/XF.npy (146 V1F inputs, 9 Oct..6 Dec).
Stores scores of ALL rows of D (which=D) and of LAST (which=L) so the q98 line and the fixed 0.025 line are both cut later.
VAR: BASE = V1F (146)   L = V1F + all 19 link inputs   LL = V1F + lite 4 (fplink/cache/lite.json)
usage: wf_v1f.py TASKFILE WORKER   tasks 'VAR SEED DAY'; O_EXCL locks; re-reads the task file from the top after every task.
-> research/link_all/cache/scores/V_<VAR>_s<k>_<D>.parquet, cache/imp/V_<VAR>_s<k>_<D>.json"""
import json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
V = '/root/.hermes/cache/scratch/link_f1fac/F'; C = '/root/aiden-bot/research/link_f1fac/cache'
fs = json.load(open(f'{V}/cols.json')); LKC = json.load(open(f'{V}/lk_cols.json'))
LITE = json.load(open('/root/aiden-bot/research/fplink/cache/lite.json'))
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
t00 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t00:6.0f}s] {m}', flush=True)
Xm = np.load(f'{V}/XF.npy', mmap_mode='r'); LX = np.load(f'{V}/LKV.npy')
Mk = pd.read_parquet(f'{V}/MV.parquet', columns=['mint', 'day', 'ret'])
y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1); mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy(); days = sorted(set(day))
EX = {'F1': [], 'F1L': LKC, 'F1LL': LITE}
def rows(i, ex):
    if len(i) and (np.diff(i) == 1).all(): A = np.asarray(Xm[i[0]:i[-1] + 1])
    else: A = np.asarray(Xm[i])
    if not ex: return np.ascontiguousarray(A)
    return np.hstack([A, LX[i][:, [LKC.index(c) for c in ex]]])
def tasks():
    while True:
        got = False
        for line in open(sys.argv[1]):
            if not line.strip() or line.startswith('#'): continue
            var, k, D = line.split()
            if os.path.exists(f'{C}/scores/F_{var}_s{k}_{D}.parquet') or os.path.exists(f'{C}/lock/F_{var}_s{k}_{D}'): continue
            got = True; yield line; break
        if not got: return
for line in tasks():
    var, k, D = line.split(); k = int(k)
    out = f'{C}/scores/F_{var}_s{k}_{D}.parquet'
    try: os.close(os.open(f'{C}/lock/F_{var}_s{k}_{D}', os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    ex = EX[var]; names = fs + ex
    last = days[days.index(D) - 1]
    itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
    t1 = time.time()
    if not ex:
        A = np.ascontiguousarray(np.asarray(Xm[itr[0]:itr[-1] + 1]))
    else:
        A = np.empty((len(itr), len(names)))
        for a in range(0, len(itr), 100000): A[a:a + 100000] = rows(itr[a:a + 100000], ex)
    ds = lgb.Dataset(A, y[itr], feature_name=names, free_raw_data=True); del A
    m = lgb.train({**PARAMS, 'seed': k}, ds, num_boost_round=300); del ds
    pc = m.predict(rows(icu, ex)); pt = m.predict(rows(ite, ex))
    json.dump(dict(zip(names, m.feature_importance('gain').tolist())), open(f'{C}/imp/F_{var}_s{k}_{D}.json', 'w'))
    T1 = pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'which': 'D'})
    T2 = pd.DataFrame({'mint': mint[icu], 'day': last, 's': pc, 'which': 'L'})
    pd.concat([T1, T2]).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    log(f'F {var} {k} {D}: {len(names)} inputs, train {len(itr)} rows, {time.time()-t1:.0f}s, q98(LAST) {np.quantile(pc, 0.98):.5f}')
log('done')
