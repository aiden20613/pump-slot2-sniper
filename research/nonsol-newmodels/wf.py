"""Walk-forward trainer for the newest SOL families (facgate/wf.py PARAMS: LightGBM regression, lr 0.05, 31 leaves, min leaf 500,
ff 0.8, bagging 0.8, l2 10, 300 rounds, seed k; nightly: trading day D, LAST = D-1, train days < LAST, y = clip(ret, -1, 1)).
Saves each day's MODEL (cache/models/<SERIES>_s<k>_<D>.txt) so any rows (non-SOL, SOL, LAST, D) can be scored later (pred.py).
SERIES = <src>_<var>
  src S = SOL-trained on the SOL research's own matrices (traps/cache XL/XB + rwfix rwx; = the families' models)
      N = trained on NON-SOL rows of our matrix (cache/XA.npy, B-style), P = pooled SOL + non-SOL rows of our matrix (C-style)
  var ALL = V1F 146 inputs; TRB = 146 + 7 trap-wallet own-PnL inputs (traps B); RWD = rw_ret/crash_6h -> rwD_ret/crash_6h (rwfix D)
  var SHUF (N/P only) = ALL with y shuffled within day (leak control)
usage: wf.py TASKFILE WORKER_ID  (lines 'SERIES SEED DAY'; O_EXCL locks; re-reads the file from the top after every task). env NT.
S_ALL also writes SOL-row scores of D for parity days (cache/par/) vs facgate/cache/scores/ALL."""
import json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'; T = '/root/aiden-bot/research/traps/cache'
RW = '/root/aiden-bot/research/rwfix/cache'
fs = json.load(open(f'{T}/cols_l.json')); TW = json.load(open(f'{T}/cols_tw.json'))
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))
PARDAYS = ('2026-11-20', '2026-11-24')
t00 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t00:6.0f}s] {m}', flush=True)
os.makedirs(f'{C}/models', exist_ok=True); os.makedirs(f'{C}/lock', exist_ok=True); os.makedirs(f'{C}/par', exist_ok=True)
KEEP_RW = [i for i, n in enumerate(fs) if n not in ('rw_ret_6h', 'rw_crash_6h')]
SRC = {}
def src(s):
    """returns (getrows(idx)->array, names, y, day, mint, trainmask)"""
    if s in SRC: return SRC[s]
    if s == 'S':
        M = pd.read_parquet(f'{T}/ML.parquet', columns=['mint', 'day', 'ret'])
        XL = np.load(f'{T}/XL.npy', mmap_mode='r'); XB = np.load(f'{T}/XB.npy', mmap_mode='r')
        RX = pd.read_parquet(f'{RW}/rwx.parquet', columns=['mint', 'rwD_ret_6h', 'rwD_crash_6h'])
        assert (RX.mint.to_numpy()[:len(M)] == M.mint.to_numpy()).all()
        rwd = RX[['rwD_ret_6h', 'rwD_crash_6h']].to_numpy(np.float64)[:len(M)]
        X = {'ALL': lambda i: np.asarray(XL[i]), 'SHUF': lambda i: np.asarray(XL[i]), 'TRB': lambda i: np.asarray(XB[i]),
             'RWD': lambda i: np.hstack([np.asarray(XL[i])[:, KEEP_RW], rwd[i]])}
        SRC[s] = (X, M, np.ones(len(M), bool))
    else:
        M = pd.read_parquet(f'{C}/MA.parquet', columns=['mint', 'day', 'ret', 'nonsol'])
        XA = np.load(f'{C}/XA.npy', mmap_mode='r'); ca = json.load(open(f'{C}/cols_a.json'))
        ia = [ca.index(c) for c in fs]; itw = [ca.index(c) for c in TW]; irw = [ca.index(c) for c in ('rwD_ret_6h', 'rwD_crash_6h')]
        X = {'ALL': lambda i: np.asarray(XA[i])[:, ia], 'SHUF': lambda i: np.asarray(XA[i])[:, ia],
             'TRB': lambda i: np.asarray(XA[i])[:, ia + itw], 'RWD': lambda i: np.asarray(XA[i])[:, [ia[j] for j in KEEP_RW] + irw]}
        SRC[s] = (X, M, M.nonsol.to_numpy(bool) if s == 'N' else np.ones(len(M), bool))
    return SRC[s]
NAMES = {'ALL': fs, 'SHUF': fs, 'TRB': fs + TW, 'RWD': [fs[i] for i in KEEP_RW] + ['rwD_ret_6h', 'rwD_crash_6h']}
def tasks():
    while True:
        got = False
        for line in open(sys.argv[1]):
            if not line.strip() or line.startswith('#'): continue
            ser, k, D = line.split()
            if os.path.exists(f'{C}/models/{ser}_s{k}_{D}.txt') or os.path.exists(f'{C}/lock/{ser}_s{k}_{D}'): continue
            got = True; yield line; break
        if not got: return
for line in tasks():
    ser, k, D = line.split(); k = int(k); s, var = ser.split('_')
    out = f'{C}/models/{ser}_s{k}_{D}.txt'
    try: os.close(os.open(f'{C}/lock/{ser}_s{k}_{D}', os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    X, M, base = src(s); day = M.day.to_numpy()
    days = sorted(set(day)); last = (pd.Timestamp(D) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    itr = np.nonzero((day < last) & base & M.ret.notna().to_numpy())[0]
    y = np.clip(M.ret.to_numpy(np.float64)[itr], -1, 1)
    if var == 'SHUF':
        rng = np.random.default_rng(1000 + k); dd = day[itr]
        for d_ in np.unique(dd):
            j = np.nonzero(dd == d_)[0]; y[j] = y[rng.permutation(j)]
    t1 = time.time()
    A = np.empty((len(itr), len(NAMES[var])), dtype=np.float32 if s in 'NP' else np.float64)   # N/P: float32 to fit 3 workers in 8 GB
    for a in range(0, len(itr), 100000): A[a:a + 100000] = X[var](itr[a:a + 100000])
    ds = lgb.Dataset(A, y, feature_name=NAMES[var], free_raw_data=True); del A
    m = lgb.train({**PARAMS, 'seed': k}, ds, num_boost_round=300); del ds
    m.save_model(out + '.tmp'); os.replace(out + '.tmp', out)
    if s == 'S' and var == 'ALL' and D in PARDAYS:
        ite = np.nonzero(day == D)[0]
        pd.DataFrame({'mint': M.mint.to_numpy()[ite], 's': m.predict(X[var](ite))}).to_parquet(f'{C}/par/{ser}_s{k}_{D}.parquet')
    log(f'{ser} {k} {D}: train {len(itr)} rows, {len(NAMES[var])} inputs, {time.time()-t1:.0f}s')
log('done')
