"""Walk-forward FACTORY DETECTOR busy_full = research/factory/det.py (= learner/fac/det_prod.py) for this study.
Changes vs det.py: inputs read from this study's durable copy of the production cache (pipeline-fac/cache, copied 2 Dec 00:23 UTC:
labels, FAST feats, traces, feats2), launch tables 9 Oct .. 29 Nov, trading days 30 Oct .. 29 Nov, and it predicts EVERY launch
of day D (not only F1's top 10%) so fp / ens picks get a P too. F1 s / margin inputs = the same F1 seed (rugwave scores to
25 Nov, exits3 STORED 26-29 Nov = the same walk-forward).
    python det.py SEED [SEED ...]  -> cache/det/busy_full_s<seed>.parquet (mint, day, p, s, cut, fac, rug)
"""
import glob, os, sys, time, gc
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/stackfp')
from fac_cols import FP, FAST, TRALL  # learner/fac/wf.py column lists
F = '/root/aiden-bot/research/stackfp/cache'; RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'
os.makedirs(f'{F}/det', exist_ok=True)
PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
ROUNDS = 300
LIVE = os.environ.get('LIVE') == '1'   # live-check mode: trading day 30 Nov only (seed 1), F1 score of 30 Nov = the production cache's
END = '2026-11-30' if LIVE else '2026-11-29'
DAYS = ['2026-11-30'] if LIVE else pd.date_range('2026-10-30', '2026-11-29').strftime('%Y-%m-%d').tolist()
ALLD = pd.date_range('2026-10-30', END).strftime('%Y-%m-%d').tolist()
LFILES = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if f[-18:-8] <= END]
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)
def f1_scores(seed):
    fl = [pd.read_parquet(f'{RW}/F1_s{seed}_{d}.parquet' if d <= '2026-11-25' else f'{E3}/STORED_s{seed}_{d}.parquet' if d <= '2026-11-29'
                          else f'{F}/scores/F1prod_s{seed}_{d}.parquet', columns=['mint', 's', 'cut']) for d in ALLD]
    return pd.concat(fl, ignore_index=True).drop_duplicates('mint').set_index('mint')
def load():
    M = []; parts = []
    for f in LFILES:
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
    seeds = [int(x) for x in sys.argv[1:]]
    M, Xm, fs, srs = load()
    log(f'busy full: {len(M)} rows, {len(fs)} inputs, factory rate {M.fac.mean():.4f}, matrix {Xm.nbytes/1e9:.2f} GB')
    y = M.fac.to_numpy(); day = M.day.to_numpy(); alld = sorted(set(day))
    for seed in seeds:
        out = f'{F}/det/busy_full_s{seed}' + ('_live' if LIVE else '') + '.parquet'
        if os.path.exists(out): continue
        Sc = f1_scores(seed).reindex(M.mint)
        s = Sc.s.to_numpy(); cut = Sc.cut.to_numpy()
        Xm[:, -2] = s; Xm[:, -1] = s - cut
        popm = srs >= 8
        R = []
        for d in DAYS:
            last = alld[alld.index(d) - 1]
            itr = popm & (day < last); ite = day == d
            T = M.loc[ite, ['mint', 'day', 'fac', 'rug']].copy(); T['s'] = s[ite]; T['cut'] = cut[ite]
            m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(Xm[itr], y[itr], feature_name=fs, free_raw_data=True), num_boost_round=ROUNDS)
            T['p'] = m.predict(Xm[ite]); del m
            log(f'busy full s{seed} {d}: train {int(itr.sum())} rows, factory {int(y[itr].sum())}, pred {int(ite.sum())}')
            R.append(T); gc.collect()
        pd.concat(R).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    log('done')
