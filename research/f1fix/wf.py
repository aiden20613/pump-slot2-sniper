"""f1fix NIGHTLY walk-forward (same convention as research/rugwave/wf.py = learner/f1_daily.py: trading day D, LAST = D-1,
train on days < LAST, cut = q98 / q99 of the model's LAST scores, daily.py PARAMS, 300 rounds, seed = SEED).
Variants (inputs x target):
  V0    fp81 + FAST16, y = clip(ret, -1, 1)                       (= live F1; parity vs stored scores)
  V1    V0 + NEW 18 bait inputs
  V1F   V1 + feats2 32 factory-detector inputs (factory-wallet history, wallet pairs, multi-buy txs, market factory share)
  V4t   V0 inputs, target: y where ret < -0.4 multiplied by 2        (rugs count double in the target)
  V4w   V0 inputs, y unchanged, sample weight 3 on rugs (ret < -0.4)
  V5t / V5w   V1 inputs + the V4t / V4w target
  base  fp81 only (paper fp, for 'purple' agreement)
    python wf.py VARIANT SEED [SEED..]    env DAYS=a..b (default 2026-10-30..2026-12-02), NT threads
-> cache/scores/<VAR>_s<seed>_<D>.parquet: mint, day, s, cut, cut99 ; train seconds logged
NO LOOK-AHEAD: a day-D model sees only rows of days < D-1 (their outcomes ended by D-1 00:02); D-1 only sets the cutoff.
"""
import json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
S = '/root/aiden-bot/research/f1fix/cache'
C = json.load(open(f'{S}/cols.json'))
ALL = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
V0 = C['FP'] + C['FAST']; V1 = V0 + C['NEW']; V1F = V1 + C['F2']
VAR = {'V0': (V0, None), 'V1': (V1, None), 'V1F': (V1F, None), 'V4t': (V0, 't2'), 'V4w': (V0, 'w3'),
       'V5t': (V1, 't2'), 'V5w': (V1, 'w3'), 'base': (C['FP'], None)}
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

def target(ret, mode):
    y = np.clip(ret, -1, 1); w = None
    if mode == 't2': y = np.where(ret < -0.4, 2.0 * y, y)
    if mode == 'w3': w = np.where(ret < -0.4, 3.0, 1.0)
    return y, w

if __name__ == '__main__':
    var = sys.argv[1]; ids = [int(x) for x in sys.argv[2:]]
    fs, mode = VAR[var]
    cols = np.array([ALL.index(c) for c in fs])
    Xm = np.load(f'{S}/X.npy', mmap_mode='r')
    Mk = pd.read_parquet(f'{S}/meta.parquet', columns=['mint', 'day', 'ret'])
    ret = Mk.ret.to_numpy(np.float64); y, w = target(ret, mode)
    mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy(); days = sorted(set(day))
    a, b = os.environ.get('DAYS', '2026-10-30..2026-12-02').split('..')
    oos = [d for d in days if a <= d <= b]
    if os.environ.get('REV'): oos = oos[::-1]
    def mat(ix):
        A = np.asarray(Xm[ix]); return A if len(cols) == Xm.shape[1] else np.ascontiguousarray(A[:, cols])
    for k in ids:
        for D in oos:
            out = f'{S}/scores/{var}_s{k}_{D}.parquet'
            if os.path.exists(out): continue
            last = days[days.index(D) - 1]
            itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
            t1 = time.time()
            ds = lgb.Dataset(mat(itr), y[itr], weight=None if w is None else w[itr], feature_name=fs, free_raw_data=True)
            m = lgb.train({**PARAMS, 'seed': k}, ds, num_boost_round=300); del ds
            pc = m.predict(mat(icu)); pt = m.predict(mat(ite))
            cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
            pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
            os.replace(out + '.tmp', out)
            if var == 'V1' and k == 1 and D in ('2026-11-17', '2026-12-02'):
                imp = pd.Series(m.feature_importance('gain'), index=fs); imp = imp / imp.sum()
                imp.sort_values(ascending=False).to_csv(f'{S}/imp_{var}_s{k}_{D}.csv')
            del m
            log(f'{var} {k} {D}: train {len(itr)} rows, {time.time()-t1:.0f}s, cut {cut:.5f}, picks {(pt >= cut).sum()}')
    log('done')
