"""paper1 walk-forward scores for the 6 paper models, same rule as learner/daily.py and stackfp/wf.py:
trading day D, LAST = D-1, train on days < LAST (y = clip(ret,-1,1)), daily.py PARAMS, 300 rounds;
cut = q98 / cut99 = q99 of LAST's scores (all rows). base/template/shape/copy/fp = FEATURES[:27/:36/:49/:60/:81], seed k.
ens = FEATURES[:60] trained on BUSY rows (s_buy_sol+dev_sol >= 0.5), mean of seeds 5k-4..5k, non-busy NaN (-1e9 in the cut).
D = 2026-12-03 (no table yet): only trains + stores the cut and saves the booster(s) to cache/models/ (3 Dec scored later
from the paper bot's decision inputs). NO LOOK-AHEAD: day-D model sees days < D-1 only.
usage: python wf.py WORKER   (shared queue, claims tasks with O_EXCL files)
-> cache/scores/<M>_s<k>_<D>.parquet (mint, day, s, cut, cut99)"""
import json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
S = '/root/aiden-bot/research/paper1/cache'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FS = {'base': FP[:27], 'template': FP[:36], 'shape': FP[:49], 'copy': FP[:60], 'fp': FP, 'ens': FP[:60]}
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))
def dr(a, b): return pd.date_range(a, b).strftime('%Y-%m-%d').tolist()
ALLD = dr('2026-10-30', '2026-12-03')
TASKS = [('fp', 1, '2026-11-29')]  # parity vs stackfp base_s1
for k in (1, 2, 3, 4):
    # newest first inside a seed so NEW / 2 Dec land early
    for D in ALLD[::-1]:
        for m in ('base', 'template', 'shape', 'copy'):
            TASKS.append((m, k, D))
        if D >= '2026-11-30':
            TASKS.append(('fp', k, D))
        if D >= '2026-12-02':
            TASKS.append(('ens', k, D))
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

if __name__ == '__main__':
    w = sys.argv[1]
    Xm = np.load(f'{S}/X.npy', mmap_mode='r')
    Mk = pd.read_parquet(f'{S}/meta.parquet', columns=['mint', 'day', 'ret', 'busy'])
    y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1); mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy()
    busy = Mk.busy.to_numpy(); days = sorted(set(day)) + ['2026-12-03']
    os.makedirs(f'{S}/claims', exist_ok=True); os.makedirs(f'{S}/models', exist_ok=True)
    for model, k, D in TASKS:
        out = f'{S}/scores/{model}_s{k}_{D}.parquet'
        if os.path.exists(out):
            continue
        try:
            os.close(os.open(f'{S}/claims/{model}_s{k}_{D}', os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        fs = FS[model]; cols = np.array([FP.index(c) for c in fs])
        last = days[days.index(D) - 1]
        itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
        seeds = [k]
        if model == 'ens':
            itr = itr[busy[itr]]; seeds = list(range(5 * (k - 1) + 1, 5 * k + 1))

        def mat(ix):
            A = np.asarray(Xm[ix]); return A if len(cols) == Xm.shape[1] else np.ascontiguousarray(A[:, cols])
        Xtr = mat(itr); Xcu = mat(icu); Xte = mat(ite)
        pc, pt = [], []
        for sd in seeds:
            m = lgb.train({**PARAMS, 'seed': sd}, lgb.Dataset(Xtr, y[itr], feature_name=fs), num_boost_round=300)
            pc.append(m.predict(Xcu)); pt.append(m.predict(Xte) if len(ite) else np.zeros(0))
            if D == '2026-12-03':
                m.save_model(f'{S}/models/{model}_s{k}_sd{sd}.txt')
            del m
        del Xtr
        pc = np.mean(np.vstack(pc), axis=0); pt = np.mean(np.vstack(pt), axis=0) if len(ite) else np.zeros(0)
        if model == 'ens':
            pc = np.where(busy[icu], pc, -1e9); pt = np.where(busy[ite], pt, np.nan)
        cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
        pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'{model} s{k} {D}: train {len(itr)} (..{last}), cut {cut:.6f} cut99 {cut99:.6f}, '
            f'top2 {(pt >= cut).sum()} top1 {(pt >= cut99).sum()}')
    log('done')
