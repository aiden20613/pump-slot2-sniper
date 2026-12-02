"""Walk-forward FACTORY DETECTOR: P(factory rug = study type F1/F2) at end of slot 1.
    python det.py POP VAR SEED [SEED ...]     POP = busy (s_rsr_sol >= 8 SOL at slot 1) | top10 (F1 score >= its day's q90)
                                              VAR = full (all inputs) | nonew (without feats2 = the new causal inputs)
Inputs: F1's 97 (fp 81 + fast name/symbol rug memory 16) + F1 score s and margin s - cut (same seed; NaN before 30 Oct) + 29 traces
+ c_w_known + new feats2 (factory wallet history, market factory share 15/60 min, name/symbol factory memory, multi-buy wallets/program,
wallet-pair co-occurrence, payer == creator). Daily retrain for trading day D on population rows of days < D-1 (= days < LAST, as wf.py),
LightGBM binary 300 rounds, num_threads NT (<= 2). Predicts every launch with s >= q90 of day D (includes all picks).
float32 matrix (memory); -> F/det/<POP>_<VAR>_s<seed>.parquet (mint, day, p, s, cut, fac, rug) + imp_*.parquet
"""
import glob, os, sys, time, gc
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/protect/fac')
from wf import FP, FAST, TRALL
F = '/root/.hermes/cache/scratch/protect/fac'; RW = '/root/aiden-bot/research/rugwave/scores'
os.makedirs(f'{F}/det', exist_ok=True)
PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
ROUNDS = 300
DAYS = pd.date_range('2026-10-30', os.environ.get('LASTDAY', '2026-11-29')).strftime('%Y-%m-%d').tolist()
PRED = os.environ.get('PRED', '2026-11-29').split(',')
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)
def f1_scores(seed):
    fl = []
    for d in DAYS:
        f = f'{RW}/F1_s{seed}_{d}.parquet' if d <= '2026-11-25' else f'{F}/scores/F1_s{seed}_{d}.parquet'
        fl.append(pd.read_parquet(f, columns=['mint', 's', 'cut']))
    return pd.concat(fl, ignore_index=True).drop_duplicates('mint').set_index('mint')
def load(var):
    M = []; parts = []
    for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')):
        d = pd.read_parquet(f, columns=['mint', 'day', 'gap'] + FP)
        M.append(d[['mint', 'day', 'gap']]); parts.append(d[FP].astype(np.float32))
    M = pd.concat(M, ignore_index=True); A = pd.concat(parts, ignore_index=True); del parts
    dup = M.mint.duplicated(keep='first'); recre = M.mint.duplicated(keep=False) & ~dup
    Lb = pd.read_parquet(f'{F}/labels.parquet', columns=['mint', 'fac', 'rug']).set_index('mint')
    fac = Lb.fac.reindex(M.mint).to_numpy()
    ok = (~dup & ~recre & ~M.gap.fillna(False).astype(bool)).to_numpy() & np.isfinite(fac)
    M = M[ok].reset_index(drop=True); A = A[ok].reset_index(drop=True); gc.collect()
    idx = pd.Index(M.mint)
    X = pd.read_parquet(f'{F}/feats.parquet', columns=['mint', 'recreated'] + FAST); X = X[~X.recreated].drop(columns='recreated').set_index('mint')
    blocks = [A, X.reindex(idx).reset_index(drop=True).astype(np.float32)]; del X
    Tt = pd.read_parquet(f'{F}/traces.parquet', columns=['mint'] + TRALL + ['c_w_known']).set_index('mint')
    blocks.append(Tt.reindex(idx).reset_index(drop=True).astype(np.float32)); del Tt
    NEW = []
    if var == 'full':
        N2 = pd.read_parquet(f'{F}/feats2.parquet').drop(columns=['mid']).set_index('mint'); NEW = list(N2.columns)
        blocks.append(N2.reindex(idx).reset_index(drop=True).astype(np.float32)); del N2
    fs = FP + FAST + TRALL + ['c_w_known'] + NEW + ['s', 'margin']
    Xm = np.empty((len(M), len(fs)), np.float32); c = 0
    for b in blocks:
        Xm[:, c:c + b.shape[1]] = b.to_numpy(np.float32); c += b.shape[1]
    srs = A.s_rsr_sol.to_numpy()
    del blocks, A; gc.collect()
    M['fac'] = Lb.fac.reindex(idx).to_numpy(); M['rug'] = Lb.rug.reindex(idx).to_numpy()
    return M, Xm, fs, srs
if __name__ == '__main__':
    pop, var = sys.argv[1], sys.argv[2]; seeds = [int(x) for x in sys.argv[3:]]
    M, Xm, fs, srs = load(var)
    log(f'{pop} {var}: {len(M)} rows, {len(fs)} inputs, factory rate {M.fac.mean():.4f}, matrix {Xm.nbytes/1e9:.2f} GB')
    y = M.fac.to_numpy(); day = M.day.to_numpy(); alld = sorted(set(day))
    for seed in seeds:
        out = f'{F}/det/{pop}_{var}_s{seed}_' + '_'.join(PRED) + '.parquet'
        if os.path.exists(out): continue
        Sc = f1_scores(seed).reindex(M.mint)
        s = Sc.s.to_numpy(); cut = Sc.cut.to_numpy()
        Xm[:, -2] = s; Xm[:, -1] = s - cut
        q90 = pd.Series(s).groupby(day).transform(lambda x: x.quantile(0.90)).to_numpy()
        top10 = s >= q90
        popm = (srs >= 8) if pop == 'busy' else top10
        R, I = [], []
        for d in [x for x in DAYS if x in PRED]:
            last = alld[alld.index(d) - 1]
            itr = popm & (day < last); ite = top10 & (day == d)
            T = M.loc[ite, ['mint', 'day', 'fac', 'rug']].copy(); T['s'] = s[ite]; T['cut'] = cut[ite]
            if y[itr].sum() < 20 or itr.sum() < 500:
                T['p'] = np.nan; log(f'{d}: skip (train rows {int(itr.sum())}, factory {int(y[itr].sum())})')
            else:
                m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(Xm[itr], y[itr], feature_name=fs, free_raw_data=True), num_boost_round=ROUNDS)
                T['p'] = m.predict(Xm[ite])
                g = pd.Series(m.feature_importance('gain'), index=fs)
                I.append(pd.DataFrame({'pop': pop, 'var': var, 'seed': seed, 'day': d, 'feat': fs, 'gain': (g / g.sum()).values}))
                log(f'{pop} {var} s{seed} {d}: train {int(itr.sum())} rows, factory {int(y[itr].sum())}')
                del m
            R.append(T); gc.collect()
        pd.concat(R).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
        if I: pd.concat(I).to_parquet(f'{F}/det/imp_{pop}_{var}_s{seed}.parquet')
    log('done')
