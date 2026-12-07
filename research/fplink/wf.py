"""fplink walk-forward = paper1/wf.py rule exactly (trading day D, LAST = D-1, train days < LAST, y = clip(ret,-1,1),
paper PARAMS, 300 rounds, cut = q98 of LAST's scores), variants:
  FP   = fp's 81 inputs (paper1 rows/inputs, rebuilt to 6 Dec)
  FPL  = FP + all lk_* inputs (cache/link_<LINKTAG>.parquet)
  FPLL = FP + lite inputs (cache/lite.json)
usage: python wf.py WORKER TASKFILE   (lines 'VAR SEED DAY'; shared queue, O_EXCL claims; re-reads the task file after every claim)
-> cache/scores/<VAR>_s<k>_<D>.parquet (mint, day, s, cut, cut99), cache/imp/<VAR>_s<k>_<D>.json (gain per input)"""
import json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
S = '/root/aiden-bot/research/fplink/cache'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
LINKTAG = os.environ.get('LINKTAG', 'best')
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

if __name__ == '__main__':
    w, tf = sys.argv[1], sys.argv[2]
    Xm = np.load(f'{S}/X.npy', mmap_mode='r')
    Mk = pd.read_parquet(f'{S}/meta.parquet', columns=['mint', 'day', 'ret', 'lid'])
    y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1); mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy()
    days = sorted(set(day))
    LK = pd.read_parquet(f'{S}/link_{LINKTAG}.parquet').set_index('lid')
    LKC = [c for c in LK.columns if c.startswith('lk_')]
    LX = LK.reindex(Mk.lid.to_numpy())[LKC].to_numpy(np.float64)
    lite = json.load(open(f'{S}/lite.json')) if os.path.exists(f'{S}/lite.json') else []
    FS = {'FP': (FP, None), 'FPL': (FP + LKC, LKC), 'FPLL': (FP + lite, lite)}
    os.makedirs(f'{S}/claims', exist_ok=True); os.makedirs(f'{S}/scores', exist_ok=True); os.makedirs(f'{S}/imp', exist_ok=True)
    while True:
        tasks = [l.split() for l in open(tf) if l.strip()]
        got = None
        for v, k, D in tasks:
            out = f'{S}/scores/{v}_s{k}_{D}.parquet'
            if os.path.exists(out): continue
            try:
                os.close(os.open(f'{S}/claims/{v}_s{k}_{D}', os.O_CREAT | os.O_EXCL)); got = (v, int(k), D); break
            except FileExistsError:
                continue
        if got is None: break
        v, k, D = got
        fs, lk = FS[v]
        if v == 'FPLL':
            lite = json.load(open(f'{S}/lite.json')); assert lite, 'lite.json empty'
            lk = lite; fs = FP + lite
        last = days[days.index(D) - 1]
        itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
        def mat(ix):
            A = np.asarray(Xm[ix])
            if lk:
                A = np.hstack([A, LX[ix][:, [LKC.index(c) for c in lk]]])
            return A
        Xtr = mat(itr)
        m = lgb.train({**PARAMS, 'seed': k}, lgb.Dataset(Xtr, y[itr], feature_name=fs), num_boost_round=300)
        del Xtr
        pc = m.predict(mat(icu)); pt = m.predict(mat(ite))
        imp = dict(zip(fs, m.feature_importance('gain').tolist()))
        json.dump(imp, open(f'{S}/imp/{v}_s{k}_{D}.json', 'w'))
        cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
        out = f'{S}/scores/{v}_s{k}_{D}.parquet'
        pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'{v} s{k} {D}: train {len(itr)} (..{last}), cut {cut:.6f}, top2 {(pt >= cut).sum()}')
    log('done')
