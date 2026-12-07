"""FAST-ADAPTING rug veto: hourly-retrained detectors vs nightly, on the factory detector's own inputs (busy_full population).

Inputs (all variants) = production factory detector (learner/fac det_prod busy_full): fp 81 + FAST 16 + 29 traces + c_w_known +
31 feats2 + F1 s + margin (same seed's F1 walk-forward). Training rows = BUSY launches (s_rsr_sol >= 8), no gap, first copy.
Targets:  OLD  = old factory label (labels.py F1/F2/U)            known at ts + 155 s (label uses trades <= 150 s)
          MACH = machine label (old factory + v2 solo fast dump)  known at ts + 155 s
          GEN  = rug (ret < -0.4 under +30/-20/120 s)             known at ts + 125 s (120 s hold + slot-2 entry, strict)
Cadence:  H  = hourly: model for hour [h, h+1h) trained on every busy row whose label was KNOWN before h (ts + lag <= h). No look-ahead:
               nothing created later than h - 125/155 s is used; LightGBM bins come from rows before the period start only.
          N  = nightly as production: model for day D trained on busy rows of days < D-1 (det.py convention: ~24-48 h stale).
          D0 = daily at 00:00: trained on rows known before D 00:00 (a nightly model without the production lag).
Weights:  none | hl24 | hl6 (half-life in hours on h - ts) | w3d (only rows created in the last 3 days).
    python hourly.py SPEC[,SPEC..]   SPEC = TARGET:CADENCE:WEIGHT:SEED  e.g. OLD:H:none:1,GEN:H:hl6:1   env NPROC, PER=a..b, ROUNDS
-> cache/hr/<TARGET>_<CADENCE>_<WEIGHT>_s<seed>_<a>_<b>.parquet (mint, day, ts, p, model_t) + .times.csv (per model: rows, secs)
"""
import glob, os, sys, time, gc, multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/stackfp')
from fac_cols import FP, FAST, TRALL
R = '/root/aiden-bot/research/fastrug'; F = f'{R}/cache'; OUT = f'{F}/hr'
RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'; S2 = '/root/aiden-bot/research/fac2/cache/scores'
os.makedirs(OUT, exist_ok=True)
ROUNDS = int(os.environ.get('ROUNDS', 200))
PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)), max_bin=255)
PER = os.environ.get('PER', '2026-11-20..2026-12-02').split('..')
LFILES = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if f[-18:-8] <= '2026-12-01'] + \
         sorted(glob.glob(f'{R}/pl/launches/*.parquet'))
LAG = {'OLD': 155, 'MACH': 155, 'GEN': 125}
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

def f1_scores(seed):
    days = pd.date_range('2026-10-30', '2026-12-02').strftime('%Y-%m-%d')
    fl = []
    for d in days:
        f = (f'{RW}/F1_s{seed}_{d}.parquet' if d <= '2026-11-25' else f'{E3}/STORED_s{seed}_{d}.parquet' if d <= '2026-11-29'
             else f'{S2}/F1_s{seed}_{d}.parquet' if d <= '2026-12-01' else f'{F}/scores/F1_s{seed}_{d}.parquet')
        if os.path.exists(f): fl.append(pd.read_parquet(f, columns=['mint', 's', 'cut']))
    return pd.concat(fl, ignore_index=True).drop_duplicates('mint').set_index('mint')

def load():
    M = []; parts = []
    for f in LFILES:
        d = pd.read_parquet(f, columns=['mint', 'day', 'ts', 'gap'] + FP)
        M.append(d[['mint', 'day', 'ts', 'gap']]); parts.append(d[FP].astype(np.float32))
    M = pd.concat(M, ignore_index=True); A = pd.concat(parts, ignore_index=True); del parts
    dup = M.mint.duplicated(keep='first'); recre = M.mint.duplicated(keep=False) & ~dup
    Lb = pd.read_parquet(f'{F}/labels.parquet', columns=['mint', 'fac', 'rug']).set_index('mint')
    Lm = pd.read_parquet(f'{F}/cache_m/labels.parquet', columns=['mint', 'fac', 'v2']).set_index('mint')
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
    names = FP + FAST + TRALL + ['c_w_known'] + NEW
    Xm = np.empty((len(M), len(names) + 2), np.float32); c = 0
    for b in blocks:
        Xm[:, c:c + b.shape[1]] = b.to_numpy(np.float32); c += b.shape[1]
    assert c == len(names)
    srs = A.s_rsr_sol.to_numpy(); del blocks, A; gc.collect()
    M['OLD'] = Lb.fac.reindex(idx).to_numpy(); M['GEN'] = Lb.rug.reindex(idx).astype(float).to_numpy()
    M['MACH'] = Lm.fac.reindex(idx).to_numpy()
    return M, Xm, srs, names + ['s', 'margin']

G = {}
def job(spec):
    import lightgbm as lgb
    tgt, cad, wgt, seed = spec.split(':'); seed = int(seed)
    out = f'{OUT}/{tgt}_{cad}_{wgt}_s{seed}_{PER[0]}_{PER[1]}.parquet'
    if os.path.exists(out): return spec + ' exists'
    M, Xm0, srs, names = G['M'], G['Xm'], G['srs'], G['names']
    Sc = f1_scores(seed).reindex(M.mint); s = Sc.s.to_numpy(np.float32); cut = Sc.cut.to_numpy(np.float32)
    Xm = Xm0  # shared; the last 2 columns (s, margin) are per seed: write a private copy of just those
    SM = np.column_stack([s, s - cut]).astype(np.float32)
    y = M[tgt].to_numpy(np.float64); ts = M.ts.to_numpy(np.float64); day = M.day.to_numpy()
    known = ts + LAG[tgt]
    busy = (srs >= 8) & np.isfinite(y)
    p0 = pd.Timestamp(PER[0], tz='UTC').timestamp(); p1 = pd.Timestamp(PER[1], tz='UTC').timestamp() + 86400
    def X_of(ix):
        A = Xm[ix]; A[:, -2:] = SM[ix]; return A
    # LightGBM bin boundaries from rows created before the period only (no feature-distribution look-ahead)
    ref_ix = np.nonzero(busy & (ts < p0))[0]
    ref = lgb.Dataset(X_of(ref_ix), y[ref_ix], feature_name=names, params={'max_bin': 255, 'verbose': -1}, free_raw_data=False).construct()
    # (a subset-of-one-binned-Dataset shortcut was tried and dropped: weighted subsets did not reproduce the re-binned result)
    if cad == 'H': starts = np.arange(p0, p1, 3600.0)
    else: starts = np.arange(p0, p1, 86400.0)
    R_, TT = [], []
    alld = sorted(set(day))
    for h in starts:
        if cad == 'H' or cad == 'D0':
            itr = np.nonzero(busy & (known <= h))[0]
        else:  # N: days < D-1
            D = pd.Timestamp(h, unit='s', tz='UTC').strftime('%Y-%m-%d'); last = alld[alld.index(D) - 1]
            itr = np.nonzero(busy & (day < last))[0]
        if wgt == 'w3d': itr = itr[ts[itr] >= h - 3 * 86400]
        w = None
        if wgt.startswith('hl'): w = 0.5 ** ((h - ts[itr]) / (3600.0 * float(wgt[2:])))
        span = 3600.0 if cad == 'H' else 86400.0
        ite = np.nonzero((ts >= h) & (ts < h + span))[0]
        if len(ite) == 0: continue
        tt = time.time()
        ds = lgb.Dataset(X_of(itr), y[itr], weight=w, feature_name=names, reference=ref, free_raw_data=True)
        m = lgb.train({**PARAMS, 'seed': seed}, ds, num_boost_round=ROUNDS)
        dt_train = time.time() - tt
        p = m.predict(X_of(ite))
        TT.append(dict(h=h, rows=len(itr), pos=int(y[itr].sum()), secs=dt_train))
        R_.append(pd.DataFrame({'mint': M.mint.to_numpy()[ite], 'day': day[ite], 'ts': ts[ite], 'p': p, 'model_t': h}))
        del m, ds; gc.collect()
        if len(TT) % 24 == 1 or cad != 'H':
            print(f'[{time.strftime("%H:%M:%S")}] {spec} {pd.Timestamp(h, unit="s")}: train {len(itr)} pos {int(y[itr].sum())} {dt_train:.1f}s pred {len(ite)}', flush=True)
    pd.concat(R_).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    pd.DataFrame(TT).to_csv(out.replace('.parquet', '.times.csv'), index=False)
    return f'{spec} done, mean train {np.mean([t["secs"] for t in TT]):.1f}s x {len(TT)}'

if __name__ == '__main__':
    specs = sys.argv[1].split(',')
    M, Xm, srs, names = load()
    log(f'loaded {len(M)} rows, matrix {Xm.shape} {Xm.nbytes/1e9:.2f} GB; days {M.day.min()}..{M.day.max()}; '
        f'OLD {np.nanmean(M.OLD):.4f} MACH {np.nanmean(M.MACH):.4f} GEN {np.nanmean(M.GEN):.4f}')
    G.update(M=M, Xm=Xm, srs=srs, names=names)
    if len(specs) == 1 or int(os.environ.get('NPROC', 3)) == 1:
        for sp in specs: log(job(sp))
    else:
        with mp.get_context('fork').Pool(int(os.environ.get('NPROC', 3))) as pool:
            for r in pool.imap_unordered(job, specs): log(r)
    log('all done')
