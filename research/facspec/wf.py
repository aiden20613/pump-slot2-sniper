"""Walk-forward V1F = research/f1fix/wf.py / traps/wf_b.py (nightly: trading day D, LAST = D-1, train days < LAST, same PARAMS,
300 rounds, seed k) on the learner-built V1F matrix research/traps/cache/XL.npy (146 inputs, days to 3 Dec) + X1204.npy (4 Dec
to ~13:34 UTC, live-replay rows). Stores scores of ALL rows of D (s) and of LAST (sL) so any buy line can be re-cut later.
VAR: ALL            = train on every launch (= V1F live learner)
     C_<gate>       = train only on launches NOT flagged by gate <gate> (cache/gate_<gate>.parquet: column mint = gated mints)
Task queue: tasks file lines 'VAR SEED DAY'; workers claim with O_EXCL lock files.
Quiet window: worker id >= 3 sleeps during 00:20-01:05 UTC (scope cut to 300%/6G at 00:40).
usage: wf.py TASKFILE WORKER_ID   env NT threads
"""
import json, os, sys, time, datetime as dt
import numpy as np, pandas as pd, lightgbm as lgb
T = '/root/aiden-bot/research/traps/cache'; C = '/root/aiden-bot/research/facspec/cache'; GC = '/root/aiden-bot/research/facgate/cache'
fs = json.load(open(f'{T}/cols_l.json'))
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
WID = int(sys.argv[2])
t00 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t00:6.0f}s] {m}', flush=True)
def quiet_wait():
    while WID >= 3:
        u = dt.datetime.utcnow(); m = u.hour * 60 + u.minute
        if 20 <= m < 65: time.sleep(60); continue
        return
Xm = np.load(f'{T}/XL.npy', mmap_mode='r'); Mk = pd.read_parquet(f'{T}/ML.parquet', columns=['mint', 'day', 'ret'])
X4 = np.load(f'{T}/X1204.npy')[:, :len(fs)]; M4 = pd.read_parquet(f'{T}/M1204.parquet')
y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1); mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy(); days = sorted(set(day)) + ['2026-12-04']
os.makedirs(f'{C}/scores', exist_ok=True); os.makedirs(f'{C}/lock', exist_ok=True)
GM = {}
def gmask(var):
    if var == 'ALL': return None
    if var not in GM:
        g = set(pd.read_parquet(f'{GC}/gate_{var[2:]}.parquet').mint)
        GM[var] = np.fromiter((m in g for m in mint), bool, len(mint))
    return GM[var]
def tasks():
    while True:
        got = False
        for line in open(sys.argv[1]):
            if not line.strip() or line.startswith('#'): continue
            var, k, D = line.split()
            if os.path.exists(f'{C}/scores/{var}_s{k}_{D}.parquet') or os.path.exists(f'{C}/lock/{var}_s{k}_{D}'): continue
            got = True; yield line; break     # re-read the file from the top after every task (priority order)
        if not got:
            if os.path.exists(f'{C}/STOP'): return
            time.sleep(30)
for line in tasks():
    var, k, D = line.split(); k = int(k)
    out = f'{C}/scores/{var}_s{k}_{D}.parquet'
    if os.path.exists(out): continue
    quiet_wait()
    try: os.close(os.open(f'{C}/lock/{var}_s{k}_{D}', os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    last = days[days.index(D) - 1]
    trm = day < last; g = gmask(var)
    if g is not None: trm = trm & ~g
    itr = np.nonzero(trm)[0]; icu = np.nonzero(day == last)[0]
    t1 = time.time()
    if (np.diff(itr) == 1).all(): A = np.ascontiguousarray(np.asarray(Xm[itr[0]:itr[-1] + 1]))
    else:
        A = np.empty((len(itr), Xm.shape[1]))
        for a in range(0, len(itr), 100000): A[a:a + 100000] = Xm[itr[a:a + 100000]]
    ds = lgb.Dataset(A, y[itr], feature_name=fs, free_raw_data=True); del A
    m = lgb.train({**PARAMS, 'seed': k}, ds, num_boost_round=300); del ds
    pc = m.predict(np.asarray(Xm[icu]))
    if D == '2026-12-04': pt = m.predict(X4); tm = M4.mint.to_numpy()
    else:
        ite = np.nonzero(day == D)[0]; pt = m.predict(np.asarray(Xm[ite])); tm = mint[ite]
    T1 = pd.DataFrame({'mint': tm, 'day': D, 's': pt, 'which': 'D'})
    T2 = pd.DataFrame({'mint': mint[icu], 'day': last, 's': pc, 'which': 'L'})
    pd.concat([T1, T2]).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    log(f'{var} {k} {D}: train {len(itr)} rows, {time.time()-t1:.0f}s, q98(all LAST) {np.quantile(pc, 0.98):.5f}')
log('done')
