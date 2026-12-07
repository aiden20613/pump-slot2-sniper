"""skidea NIGHTLY walk-forward = hotfix/wf.py (= f1fix wf: same rows, PARAMS, 300 rounds, seed, q98 cut of LAST scores) on the
EXTENDED cache (hotfix/ext/cache: 9 Oct - 2 Dec 17:30 UTC), variants:
  V1F      reproduction (must equal f1fix / hotfix scores)
  V1F_L3   I1: target = +30/-20/120 s result of a fill ONE SLOT LATER (slot 3), clipped +-1 like the live target (cache/y3.npy)
  V1F_NC   I2: V1F inputs + 26 richer name-copy inputs (cache/nc.npy)
  V1F_L3NC both
    python wf.py VARIANT SEED DAY [DAY..]   env NT threads
-> cache/scores/<VAR>_s<seed>_<D>.parquet: mint, day, s, cut, cut99   (2 Dec rows = launches to 17:30 UTC)
NO LOOK-AHEAD: a day-D model trains on rows of days < D-1 only (their late-fill outcomes are known by then); D-1 only sets the cutoff.
"""
import json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
EC = '/root/aiden-bot/research/hotfix/ext/cache'; K = '/root/aiden-bot/research/skidea/cache'
C = json.load(open(f'{EC}/cols.json'))
ALL = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

if __name__ == '__main__':
    var, k = sys.argv[1], int(sys.argv[2]); oos = sys.argv[3:]
    Xm = np.load(f'{K}/X.npy', mmap_mode='r')   # f1fix rows < 2 Dec + ext rows 2 Dec (mkx.py) = exactly the baseline's inputs
    Mk = pd.read_parquet(f'{EC}/meta.parquet', columns=['mint', 'day', 'ret'])
    y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1)
    if 'L3' in var: y = np.clip(np.load(f'{K}/y3.npy'), -1, 1)
    fs = list(ALL); NC = None
    if 'NC' in var:
        NC = np.load(f'{K}/nc.npy', mmap_mode='r'); fs += json.load(open(f'{K}/nc_cols.json'))
    mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy(); days = sorted(set(day))
    def mat(ix):
        if NC is None: return np.asarray(Xm[ix])
        A = np.empty((len(ix), len(fs))); A[:, :Xm.shape[1]] = Xm[ix]; A[:, Xm.shape[1]:] = NC[ix]; return A
    for D in oos:
        out = f'{K}/scores/{var}_s{k}_{D}.parquet'
        if os.path.exists(out): continue
        last = days[days.index(D) - 1]
        itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
        t1 = time.time()
        ds = lgb.Dataset(mat(itr), y[itr], feature_name=fs, free_raw_data=True)
        m = lgb.train({**PARAMS, 'seed': k}, ds, num_boost_round=300); del ds
        pc = m.predict(mat(icu)); pt = m.predict(mat(ite))
        cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
        if D == '2026-12-02': m.save_model(f'{K}/models/{var}_s{k}_{D}.txt')
        pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'{var} {k} {D}: {len(fs)} inputs, train {len(itr)} rows, {time.time()-t1:.0f}s, cut {cut:.5f}, picks {(pt >= cut).sum()}')
