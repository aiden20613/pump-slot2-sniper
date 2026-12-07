"""Walk-forward FACTORY DETECTOR busy_full (= research/factory/det.py = learner/fac/det_prod.py = stackfp/det.py), 3 variants:
  OLD  target = old factory label (F1/F2/U), inputs as production (FP 81 + FAST 16 + 29 traces + c_w_known + 31 feats2 + s + margin)
  N1   target = MACHINE label (old factory + v2 solo fast dump), SAME inputs
  N2   target = MACHINE label, feats2 recomputed on the machine label (fw_/mk_/nmf/syf/mb_outer_fac/pr_fac) + 2 added inputs
       cr_mrugs, cr_mrugshare (creator wallet's earlier machine rugs as creator or slot 0-1 buyer)
Trading days 30 Oct .. 1 Dec; model for D trained on BUSY (s_rsr_sol >= 8) launches of days < D-1; predicts every launch of D.
F1 s/margin = the same seed's walk-forward (rugwave to 25 Nov, exits3 STORED 26-29 Nov, fac2 wf 30 Nov-1 Dec).
LightGBM PARAMS/300 rounds as det.py, num_threads 1, one forked worker per (variant, seed) job (matrix shared copy-on-write).
    python det2.py JOBS   e.g. OLD:1,N1:1,N2:1,OLD:2,N1:2,N2:2   env NPROC (default 6)
-> cache/det/<VAR>_s<seed>.parquet (mint, day, p, fac_old, fac_m, v2, rug)
"""
import glob, os, sys, time, gc, multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/stackfp')
from fac_cols import FP, FAST, TRALL
F = '/root/aiden-bot/pipeline-fac/cache'; FM = '/root/aiden-bot/research/fac2/cache_m'; OUT = '/root/aiden-bot/research/fac2/cache/det'
RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'; S2 = '/root/aiden-bot/research/fac2/cache/scores'
os.makedirs(OUT, exist_ok=True)
PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=1)
ROUNDS = 300
END = '2026-12-01'
DAYS = pd.date_range('2026-10-30', END).strftime('%Y-%m-%d').tolist()
LFILES = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if f[-18:-8] <= END]
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

def f1_scores(seed):
    fl = []
    for d in DAYS:
        f = f'{RW}/F1_s{seed}_{d}.parquet' if d <= '2026-11-25' else f'{E3}/STORED_s{seed}_{d}.parquet' if d <= '2026-11-29' else f'{S2}/F1_s{seed}_{d}.parquet'
        fl.append(pd.read_parquet(f, columns=['mint', 's', 'cut']))
    return pd.concat(fl, ignore_index=True).drop_duplicates('mint').set_index('mint')

def load():
    M = []; parts = []
    for f in LFILES:
        d = pd.read_parquet(f, columns=['mint', 'day', 'gap'] + FP)
        M.append(d[['mint', 'day', 'gap']]); parts.append(d[FP].astype(np.float32))
    M = pd.concat(M, ignore_index=True); A = pd.concat(parts, ignore_index=True); del parts
    dup = M.mint.duplicated(keep='first'); recre = M.mint.duplicated(keep=False) & ~dup
    Lb = pd.read_parquet(f'{F}/labels.parquet', columns=['mint', 'fac', 'rug']).set_index('mint')
    Lm = pd.read_parquet(f'{FM}/labels.parquet', columns=['mint', 'fac', 'v2']).set_index('mint')
    fac = Lb.fac.reindex(M.mint).to_numpy()
    ok = (~dup & ~recre & ~M.gap.fillna(False).astype(bool)).to_numpy() & np.isfinite(fac)
    M = M[ok].reset_index(drop=True); A = A[ok].reset_index(drop=True); gc.collect()
    idx = pd.Index(M.mint)
    X = pd.read_parquet(f'{F}/feats.parquet', columns=['mint', 'recreated'] + FAST); X = X[~X.recreated].drop(columns='recreated').set_index('mint')
    blocks = [A, X.reindex(idx).reset_index(drop=True).astype(np.float32)]; del X
    Tt = pd.read_parquet(f'{F}/traces.parquet', columns=['mint'] + TRALL + ['c_w_known']).set_index('mint')
    blocks.append(Tt.reindex(idx).reset_index(drop=True).astype(np.float32)); del Tt
    N2o = pd.read_parquet(f'{F}/feats2.parquet').drop(columns=['mid']).set_index('mint'); NEW = list(N2o.columns)
    blocks.append(N2o.reindex(idx).reset_index(drop=True).astype(np.float32)); del N2o
    N2m = pd.read_parquet(f'{FM}/feats2.parquet').drop(columns=['mid']).set_index('mint'); assert list(N2m.columns) == NEW
    blocks.append(N2m.reindex(idx).reset_index(drop=True).astype(np.float32)); del N2m
    CH = pd.read_parquet(f'{FM}/crhist.parquet', columns=['mint', 'cr_mrugs', 'cr_mrugshare']).set_index('mint')
    blocks.append(CH.reindex(idx).reset_index(drop=True).astype(np.float32)); del CH
    base = FP + FAST + TRALL + ['c_w_known']
    allc = base + NEW + [c + '@m' for c in NEW] + ['cr_mrugs', 'cr_mrugshare']
    Xm = np.empty((len(M), len(allc)), np.float32); c = 0
    for b in blocks:
        Xm[:, c:c + b.shape[1]] = b.to_numpy(np.float32); c += b.shape[1]
    assert c == len(allc)
    srs = A.s_rsr_sol.to_numpy()
    del blocks, A; gc.collect()
    M['fac_old'] = Lb.fac.reindex(idx).to_numpy(); M['rug'] = Lb.rug.reindex(idx).to_numpy()
    M['fac_m'] = Lm.fac.reindex(idx).to_numpy(); M['v2'] = Lm.v2.reindex(idx).to_numpy()
    ci = {k: i for i, k in enumerate(allc)}
    VARS = {'OLD': ([ci[k] for k in base + NEW], base + NEW, 'fac_old'),
            'N1': ([ci[k] for k in base + NEW], base + NEW, 'fac_m'),
            'N2': ([ci[k] for k in base] + [ci[k + '@m'] for k in NEW] + [ci['cr_mrugs'], ci['cr_mrugshare']], base + NEW + ['cr_mrugs', 'cr_mrugshare'], 'fac_m')}
    return M, Xm, srs, VARS

G = {}
def job(spec):
    import lightgbm as lgb
    var, seed = spec.split(':'); seed = int(seed)
    out = f'{OUT}/{var}_s{seed}.parquet'
    if os.path.exists(out): return spec + ' exists'
    M, Xm, srs, VARS = G['M'], G['Xm'], G['srs'], G['VARS']
    cols, names, ycol = VARS[var]; cols = np.array(cols)
    fs = names + ['s', 'margin']
    Sc = f1_scores(seed).reindex(M.mint); s = Sc.s.to_numpy(np.float32); cut = Sc.cut.to_numpy(np.float32)
    y = M[ycol].to_numpy(); day = M.day.to_numpy(); alld = sorted(set(day)); popm = srs >= 8
    R = []
    for d in DAYS:
        last = alld[alld.index(d) - 1]
        itr = np.nonzero(popm & (day < last))[0]; ite = np.nonzero(day == d)[0]
        Xtr = np.hstack([Xm[itr][:, cols], s[itr, None], (s - cut)[itr, None]])
        m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(Xtr, y[itr], feature_name=fs, free_raw_data=True), num_boost_round=ROUNDS)
        del Xtr
        T = M.loc[ite, ['mint', 'day', 'fac_old', 'fac_m', 'v2', 'rug']].copy()
        T['p'] = m.predict(np.hstack([Xm[ite][:, cols], s[ite, None], (s - cut)[ite, None]]))
        if d == DAYS[-1]:
            imp = pd.Series(m.feature_importance('gain'), index=fs); (imp / imp.sum()).sort_values(ascending=False).to_csv(f'{OUT}/imp_{var}_s{seed}.csv')
        del m
        R.append(T); gc.collect()
        print(f'[{time.strftime("%H:%M:%S")}] {var} s{seed} {d}: train {len(itr)} pos {int(np.nansum(y[itr]))} pred {len(ite)}', flush=True)
    pd.concat(R).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    return spec + ' done'

if __name__ == '__main__':
    specs = sys.argv[1].split(',')
    M, Xm, srs, VARS = load()
    log(f'loaded {len(M)} rows, matrix {Xm.shape} {Xm.nbytes/1e9:.2f} GB; fac_old {np.nanmean(M.fac_old):.4f} fac_m {np.nanmean(M.fac_m):.4f}')
    G.update(M=M, Xm=Xm, srs=srs, VARS=VARS)
    ctx = mp.get_context('fork')
    with ctx.Pool(int(os.environ.get('NPROC', 6))) as pool:
        for r in pool.imap_unordered(job, specs):
            log(r)
    log('all done')
