"""link_all paper-model walk-forward = research/paper1/wf.py rule exactly (trading day D, LAST = D-1, train on days < LAST,
y = clip(ret,-1,1), daily.py PARAMS, 300 rounds; cut = q98 / cut99 = q99 of LAST's scores) on fplink/cache/X.npy (fp's 81
inputs, rows 9 Oct..6 Dec, = paper1 X.npy on shared rows). base/template/shape/copy = FP[:27/:36/:49/:60], seed k.
ens = FP[:60] trained on BUSY rows (s_buy_sol+dev_sol >= 0.5), mean of seeds 5k-4..5k, non-busy NaN (-1e9 in the cut).
VAR: <model> (baseline) | <model>+L (all 19 link inputs, fplink link_best) | <model>+LL (lite 4, fplink lite.json)
usage: wf_paper.py TASKFILE WORKER  tasks 'VAR SEED DAY' ; NT threads
-> research/link_all/cache/scores/P_<VAR>_s<k>_<D>.parquet (mint, day, s, cut, cut99), cache/imp/P_..json"""
import json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
FL = '/root/aiden-bot/research/fplink/cache'; C = '/root/aiden-bot/research/link_all/cache'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FS = {'base': FP[:27], 'template': FP[:36], 'shape': FP[:49], 'copy': FP[:60], 'ens': FP[:60]}
LITE = json.load(open(f'{FL}/lite.json'))
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)
Xm = np.load(f'{FL}/X.npy', mmap_mode='r')
Mk = pd.read_parquet(f'{FL}/meta.parquet', columns=['mint', 'day', 'ret', 'lid', 's_buy_sol', 'dev_sol'])
y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1); mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy()
busy = ((Mk.s_buy_sol + Mk.dev_sol) >= 0.5).to_numpy(); days = sorted(set(day))
LK = pd.read_parquet(f'{FL}/link_best.parquet').set_index('lid'); LKC = [c for c in LK.columns if c.startswith('lk_')]
LX = LK.reindex(Mk.lid.to_numpy())[LKC].to_numpy(np.float64); del LK
def tasks():
    while True:
        got = False
        for line in open(sys.argv[1]):
            if not line.strip() or line.startswith('#'): continue
            var, k, D = line.split()
            if os.path.exists(f'{C}/scores/P_{var}_s{k}_{D}.parquet') or os.path.exists(f'{C}/lock/P_{var}_s{k}_{D}'): continue
            got = True; yield line; break
        if not got: return
for line in tasks():
    var, k, D = line.split(); k = int(k)
    out = f'{C}/scores/P_{var}_s{k}_{D}.parquet'
    try: os.close(os.open(f'{C}/lock/P_{var}_s{k}_{D}', os.O_CREAT | os.O_EXCL))
    except FileExistsError: continue
    model, ext = (var.split('+') + [''])[:2]
    ex = {'': [], 'L': LKC, 'LL': LITE}[ext]
    fs = FS[model]; cols = np.array([FP.index(c) for c in fs]); names = fs + ex
    last = days[days.index(D) - 1]
    itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
    seeds = [k]
    if model == 'ens':
        itr = itr[busy[itr]]; seeds = list(range(5 * (k - 1) + 1, 5 * k + 1))
    def mat(ix):
        A = np.asarray(Xm[ix]); A = A if len(cols) == Xm.shape[1] else np.ascontiguousarray(A[:, cols])
        return np.hstack([A, LX[ix][:, [LKC.index(c) for c in ex]]]) if ex else A
    Xtr = mat(itr); Xcu = mat(icu); Xte = mat(ite)
    pc, pt, imp = [], [], np.zeros(len(names))
    for sd in seeds:
        m = lgb.train({**PARAMS, 'seed': sd}, lgb.Dataset(Xtr, y[itr], feature_name=names), num_boost_round=300)
        pc.append(m.predict(Xcu)); pt.append(m.predict(Xte)); imp += m.feature_importance('gain'); del m
    del Xtr
    pc = np.mean(np.vstack(pc), axis=0); pt = np.mean(np.vstack(pt), axis=0)
    if model == 'ens':
        pc = np.where(busy[icu], pc, -1e9); pt = np.where(busy[ite], pt, np.nan)
    cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
    json.dump(dict(zip(names, imp.tolist())), open(f'{C}/imp/P_{var}_s{k}_{D}.json', 'w'))
    pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
    os.replace(out + '.tmp', out)
    log(f'P {var} s{k} {D}: train {len(itr)} (..{last}), cut {cut:.6f} cut99 {cut99:.6f}, top2 {(pt >= cut).sum()} top1 {(pt >= cut99).sum()}')
log('done')
