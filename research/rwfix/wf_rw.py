"""Walk-forward V1F with repeat-wallet input variants = research/facgate/wf.py (nightly: trading day D, LAST = D-1, train days
< LAST, same PARAMS, 300 rounds, seed k) on XL.npy/X1204.npy with rw columns swapped per variant (cache/rwx.parquet).
Stores scores of ALL rows of D (which=D) and of LAST (which=L) -> any buy line can be cut later.
VAR: A    drop rw_ret_6h, rw_crash_6h
     B    replace them with rwA_ret_6h, rwA_crash_6h, rwA_crsol_sh   (all early buyers, SOL-weighted)
     D    replace them with rwD_ret_6h, rwD_crash_6h                  (busiest wallet excluding buy-everything wallets)
     R0   control: our re-implementation of the live rw_ret_6h/rw_crash_6h (same rule, research early-buyer set)
     A+C / B+C / D+C  plus own_wmean, own_worst, own_best, own_lose_sh (wallets' own PnL, last 20)
usage: wf_rw.py TASKFILE WORKER_ID   env NT threads.  Task lines 'VAR SEED DAY'; O_EXCL locks; re-reads tasks from the top.
Quiet window: workers with id >= 4 sleep 00:20-01:05 UTC."""
import json, os, sys, time, datetime as dt
import numpy as np, pandas as pd, lightgbm as lgb
T = '/root/aiden-bot/research/traps/cache'; C = '/root/aiden-bot/research/rwfix/cache'
fs = json.load(open(f'{T}/cols_l.json'))
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
WID = int(sys.argv[2]); t00 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t00:6.0f}s] {m}', flush=True)
def quiet_wait():
    while WID >= 4:
        u = dt.datetime.utcnow(); m = u.hour * 60 + u.minute
        if 20 <= m < 65: time.sleep(60); continue
        return
NEWC = {'A': [], 'B': ['rwA_ret_6h', 'rwA_crash_6h', 'rwA_crsol_sh'], 'D': ['rwD_ret_6h', 'rwD_crash_6h'], 'R0': ['re_ret_6h', 're_crash_6h']}
OWN = ['own_wmean', 'own_worst', 'own_best', 'own_lose_sh']
def spec(var):
    if var == 'BASE': return list(range(len(fs))), []
    base, c = (var.split('+') + [''])[:2]
    keep = [i for i, n in enumerate(fs) if n not in ('rw_ret_6h', 'rw_crash_6h')]
    extra = NEWC[base] + (OWN if c == 'C' else [])
    return keep, extra
Xm = np.load(f'{T}/XL.npy', mmap_mode='r'); Mk = pd.read_parquet(f'{T}/ML.parquet', columns=['mint', 'day', 'ret'])
X4 = np.load(f'{T}/X1204.npy')[:, :len(fs)]; M4 = pd.read_parquet(f'{T}/M1204.parquet')
RX = pd.read_parquet(f'{C}/rwx.parquet'); n0 = len(Mk)
assert (RX.mint.to_numpy()[:n0] == Mk.mint.to_numpy()).all() and (RX.mint.to_numpy()[n0:] == M4.mint.to_numpy()).all()
y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1); mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy(); days = sorted(set(day)) + ['2026-12-04']
def rows(idx_or_4, keep, extra):
    if isinstance(idx_or_4, str):
        return np.hstack([X4[:, keep], RX[extra].to_numpy(np.float64)[n0:]])
    i = idx_or_4
    if len(i) and (np.diff(i) == 1).all(): A = np.asarray(Xm[i[0]:i[-1] + 1])[:, keep]
    else: A = np.asarray(Xm[i])[:, keep]
    return np.hstack([A, RX[extra].to_numpy(np.float64)[i]]) if extra else np.ascontiguousarray(A)
def tasks():
    while True:
        got = False
        for line in open(sys.argv[1]):
            if not line.strip() or line.startswith('#'): continue
            var, k, D = line.split()
            if os.path.exists(f'{C}/scores/{var}_s{k}_{D}.parquet') or os.path.exists(f'{C}/lock/{var}_s{k}_{D}'): continue
            got = True; yield line; break
        if not got:
            if os.path.exists(f'{C}/STOP'): return
            time.sleep(30)
for line in tasks():
    var, k, D = line.split(); k = int(k)
    out = f'{C}/scores/{var}_s{k}_{D}.parquet'
    quiet_wait()
    try: os.close(os.open(f'{C}/lock/{var}_s{k}_{D}', os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    keep, extra = spec(var); names = [fs[i] for i in keep] + extra
    last = days[days.index(D) - 1]
    itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]
    t1 = time.time()
    A = np.empty((len(itr), len(names)))
    for a in range(0, len(itr), 100000): A[a:a + 100000] = rows(itr[a:a + 100000], keep, extra)
    ds = lgb.Dataset(A, y[itr], feature_name=names, free_raw_data=True); del A
    m = lgb.train({**PARAMS, 'seed': k}, ds, num_boost_round=300); del ds
    pc = m.predict(rows(icu, keep, extra))
    if D == '2026-12-04': pt = m.predict(rows('4', keep, extra)); tm = M4.mint.to_numpy()
    else:
        ite = np.nonzero(day == D)[0]; pt = m.predict(rows(ite, keep, extra)); tm = mint[ite]
    T1 = pd.DataFrame({'mint': tm, 'day': D, 's': pt, 'which': 'D'})
    T2 = pd.DataFrame({'mint': mint[icu], 'day': last, 's': pc, 'which': 'L'})
    pd.concat([T1, T2]).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    if k == 1 and D in ('2026-12-04',):
        m.save_model(f'{C}/model_{var}_s{k}_{D}.txt')
    log(f'{var} {k} {D}: {len(names)} inputs, train {len(itr)} rows, {time.time()-t1:.0f}s, q98(LAST) {np.quantile(pc, 0.98):.5f}')
log('done')
