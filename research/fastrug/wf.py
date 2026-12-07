"""Walk-forward scores for this study (same convention as research/rugwave/wf.py: trading day D, LAST = previous day,
train days < LAST, y = clip(ret, -1, 1), daily.py PARAMS, 300 rounds, num_threads NT (<= 2)).
    python wf.py F1 SEED [SEED..]     fp 81 + FAST 16 (parity check vs rugwave / exits3 STORED; env DAYS=a..b)
    python wf.py base SEED [SEED..]   fp's 81 inputs (= the paper 'fp' model, research variant 'base'); cut = q98 of LAST
    python wf.py ens SET [SET..]      paper 'ens' (learner/daily.py): copy's 60 inputs (= fp[:60]), trained on BUSY rows
                                      (s_buy_sol + dev_sol >= 0.5), 5 regressions with seeds 5*(SET-1)+1 .. 5*SET, score = mean;
                                      non-busy = no score (NaN); cut99 = q99 of LAST over all rows with non-busy = -1e9
                                      (cut = q98 the same way, for reference). SET 1 = seeds 1..5 = the paper bot's own.
-> cache/scores/<MODEL>_s<seed|set>_<D>.parquet: mint, day, s, cut, cut99
"""
import json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
S = '/root/aiden-bot/research/fastrug/cache'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
ALL = FP + FAST
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

model = sys.argv[1]; ids = [int(x) for x in sys.argv[2:]]
fs = {'F1': ALL, 'base': FP, 'ens': FP[:60]}[model]
cols = np.array([ALL.index(c) for c in fs])
Xm = np.load(f'{S}/X.npy', mmap_mode='r')
Mk = pd.read_parquet(f'{S}/meta.parquet', columns=['mint', 'day', 'ret', 'busy'])
y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1); mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy(); busy = Mk.busy.to_numpy()
days = sorted(set(day))
a, b = os.environ.get('DAYS', '2026-10-30..2026-11-29').split('..')
oos = [d for d in days if a <= d <= b]
def mat(ix):
    A = np.asarray(Xm[ix]);  return A if len(cols) == Xm.shape[1] else np.ascontiguousarray(A[:, cols])
for k in ids:
    for D in oos:
        out = f'{S}/scores/{model}_s{k}_{D}.parquet'
        if os.path.exists(out): continue
        last = days[days.index(D) - 1]
        itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
        if model == 'ens':
            itr = itr[busy[itr]]
            seeds = list(range(5 * (k - 1) + 1, 5 * k + 1))
        else:
            seeds = [k]
        Xtr = mat(itr); Xcu = mat(icu); Xte = mat(ite)
        pc, pt = [], []
        for sd in seeds:
            m = lgb.train({**PARAMS, 'seed': sd}, lgb.Dataset(Xtr, y[itr], feature_name=fs), num_boost_round=300)
            pc.append(m.predict(Xcu)); pt.append(m.predict(Xte)); del m
        del Xtr
        pc = np.mean(np.vstack(pc), axis=0) if len(seeds) > 1 else pc[0]
        pt = np.mean(np.vstack(pt), axis=0) if len(seeds) > 1 else pt[0]
        if model == 'ens':
            pc = np.where(busy[icu], pc, -1e9); pt = np.where(busy[ite], pt, np.nan)
        cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
        pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'{model} {k} {D}: train {len(itr)} rows (..{last}), cut {cut:.5f} cut99 {cut99:.5f}, '
            f'top2 {(pt >= cut).sum()} top1 {(pt >= cut99).sum()}')
log('done')
