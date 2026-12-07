"""Extend walk-forward scores that are missing for the diversify study (same conventions as f1fix/wf.py and stackfp/wf.py:
trading day D, LAST = D-1, train on days < LAST, cut = q98 / cut99 = q99 of LAST scores, daily.py PARAMS, 300 rounds).
Cache = hotfix/ext/cache (= f1fix cache + 2 Dec launches to 17:30 UTC; same columns).
  V4t  fp81+FAST16, target y*2 where ret < -0.4          (f1fix V4t)
  V4w  fp81+FAST16, weight 3 on rugs                      (f1fix V4w)
  ens  fp[:60], busy rows only (s_buy_sol+dev_sol >= 0.5), mean of seeds 5k-4..5k, non-busy NaN / -1e9 in the cut (stackfp ens)
usage: python wf_ext.py WORKER NWORKERS   (takes tasks WORKER::NWORKERS from TASKS below, in priority order)
-> diversify/cache/scores/<VAR>_s<k>_<D>.parquet  (mint, day, s, cut, cut99)
NO LOOK-AHEAD: a day-D model sees only rows of days < D-1; D-1 only sets the cutoff.
"""
import json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
S = '/root/aiden-bot/research/hotfix/ext/cache'
O = '/root/aiden-bot/research/diversify/cache/scores'
C = json.load(open(f'{S}/cols.json'))
ALL = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
V0 = C['FP'] + C['FAST']
FS = {'V4t': V0, 'V4w': V0, 'ens': C['FP'][:60]}
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))
def dr(a, b): return pd.date_range(a, b).strftime('%Y-%m-%d').tolist()
# priority order: seed/set 1 first (stage 2), then the rest
TASKS = [('ens', 1, '2026-11-29'), ('ens', 1, '2026-11-30'), ('ens', 1, '2026-12-01'), ('ens', 1, '2026-12-02'),
         ('V4t', 1, '2026-12-02'), ('V4w', 1, '2026-12-02')]
for k in (2, 3, 4):
    TASKS += [('ens', k, d) for d in dr('2026-11-30', '2026-12-02')]
TASKS += [('V4t', k, '2026-12-02') for k in (2, 3)] + [('V4w', k, '2026-12-02') for k in (2, 3)]
TASKS += [('V4t', 4, d) for d in dr('2026-11-24', '2026-12-02')] + [('V4w', 4, d) for d in dr('2026-11-19', '2026-12-02')]
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

if __name__ == '__main__':
    w, nw = int(sys.argv[1]), int(sys.argv[2])
    Xm = np.load(f'{S}/X.npy', mmap_mode='r')
    Mk = pd.read_parquet(f'{S}/meta.parquet', columns=['mint', 'day', 'ret', 's_buy_sol', 'dev_sol'])
    ret = Mk.ret.to_numpy(np.float64); mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy()
    busy = ((Mk.s_buy_sol + Mk.dev_sol) >= 0.5).to_numpy(); days = sorted(set(day))
    for var, k, D in TASKS[w::nw]:
        out = f'{O}/{var}_s{k}_{D}.parquet'
        if os.path.exists(out): continue
        fs = FS[var]; cols = np.array([ALL.index(c) for c in fs])
        y = np.clip(ret, -1, 1); wt = None
        if var == 'V4t': y = np.where(ret < -0.4, 2.0 * y, y)
        if var == 'V4w': wt = np.where(ret < -0.4, 3.0, 1.0)
        last = days[days.index(D) - 1]
        itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
        if var == 'ens': itr = itr[busy[itr]]; seeds = list(range(5 * (k - 1) + 1, 5 * k + 1))
        else: seeds = [k]
        mat = lambda ix: np.ascontiguousarray(np.asarray(Xm[ix])[:, cols])
        t1 = time.time(); Xtr = mat(itr); Xcu = mat(icu); Xte = mat(ite); pc, pt = [], []
        for sd in seeds:
            m = lgb.train({**PARAMS, 'seed': sd}, lgb.Dataset(Xtr, y[itr], weight=None if wt is None else wt[itr], feature_name=fs),
                          num_boost_round=300)
            pc.append(m.predict(Xcu)); pt.append(m.predict(Xte)); del m
        del Xtr
        pc = np.mean(np.vstack(pc), axis=0); pt = np.mean(np.vstack(pt), axis=0)
        if var == 'ens': pc = np.where(busy[icu], pc, -1e9); pt = np.where(busy[ite], pt, np.nan)
        cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
        pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'{var} {k} {D}: train {len(itr)} rows, {time.time()-t1:.0f}s, cut {cut:.5f} cut99 {cut99:.5f}, test {len(ite)}')
    log('done')
