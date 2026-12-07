"""link_f1fac FACTORY DETECTOR walk-forward = research/fac2/det2.py OLD (= learner/fac/det_prod.py busy_full): LightGBM binary,
PARAMS/300 rounds as det.py, target = old factory label (labels.parquet fac), training rows = BUSY launches (s_rsr_sol >= 8)
of days < D-1 for trading day D, predicts every launch of D. Inputs FP 81 + FAST 16 + 29 traces + c_w_known + 31 feats2 + s + margin
(s/margin = F1 walk-forward of the same seed: link_f1fac rebuild F_F1_s<k>_<D>, = stored rugwave/exits3/fac2 to 1e-15).
Cache = COPY of pipeline-fac/cache (scratch/link_f1fac/fac, 7 Dec 12:15 UTC).
VAR  OLD = 160 inputs (production)   LK = OLD + 19 lk_*   LT = OLD + lite 4   LX = OLD + 19 lk_* + 4 factory link extras
     (lkx_gfac_n, lkx_gfac_sh, lkx_bfac_max, lkx_cfac from link_x.py; point-in-time, labels revealed at vis).
usage: det_lf.py TASKFILE   tasks 'VAR SEED DAY'; fork pool NPROC (default 3), NT threads per model (default 1)
-> cache/det/<VAR>_s<k>_<D>.parquet: mint, day, p, fac, rug, ret"""
import glob, json, os, sys, time, gc, multiprocessing as mp
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/stackfp')
from fac_cols import FP, FAST, TRALL  # noqa: E402
R = '/root/aiden-bot/research'; P = f'{R}/link_f1fac'; F = '/root/.hermes/cache/scratch/link_f1fac/fac'; OUT = f'{P}/cache/det'
os.makedirs(OUT, exist_ok=True); os.makedirs(f'{P}/cache/dlock', exist_ok=True); os.makedirs(f'{P}/cache/dimp', exist_ok=True)
PARAMS = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))
ROUNDS = 300
END = '2026-12-06'
LFILES = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if f[-18:-8] <= END]
LKC = json.load(open('/root/.hermes/cache/scratch/link_all/V/lk_cols.json')); LITE = json.load(open(f'{R}/fplink/cache/lite.json'))
XTRA = ['lkx_gfac_n', 'lkx_gfac_sh', 'lkx_bfac_max', 'lkx_cfac']
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

def f1_src(seed, d):
    mine = f'{P}/cache/scores/F_F1_s{seed}_{d}.parquet'
    if os.path.exists(mine): return mine, True
    if d <= '2026-11-25': return f'{R}/rugwave/scores/F1_s{seed}_{d}.parquet', False
    if d <= '2026-11-29': return f'{R}/exits3/cache/scores/STORED_s{seed}_{d}.parquet', False
    if d <= '2026-12-01': return f'{R}/fac2/cache/scores/F1_s{seed}_{d}.parquet', False
    return None, False

def f1_scores(seed, days):
    fl = []
    for d in days:
        f, mine = f1_src(seed, d)
        if f is None: raise FileNotFoundError(f'F1 s{seed} {d}')
        a = pd.read_parquet(f)
        if mine:
            q = float(np.quantile(a[a.which == 'L'].s, 0.98)); a = a[a.which == 'D'].assign(cut=q)
        fl.append(a[['mint', 's', 'cut']])
    return pd.concat(fl, ignore_index=True).drop_duplicates('mint').set_index('mint')

def load():
    M = []; parts = []
    for f in LFILES:
        d = pd.read_parquet(f, columns=['mint', 'day', 'gap'] + FP)
        M.append(d[['mint', 'day', 'gap']]); parts.append(d[FP].astype(np.float32))
    M = pd.concat(M, ignore_index=True); A = pd.concat(parts, ignore_index=True); del parts
    dup = M.mint.duplicated(keep='first'); recre = M.mint.duplicated(keep=False) & ~dup
    Lb = pd.read_parquet(f'{F}/labels.parquet', columns=['mint', 'fac', 'rug', 'ret']).drop_duplicates('mint').set_index('mint')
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
    # link inputs (fplink L.parquet lid = launch-table row; first copy of each mint)
    Lf = pd.read_parquet(f'{R}/fplink/cache/L.parquet', columns=['mint', 'first'])
    LX = pd.read_parquet(f'{P}/cache/link_x30.parquet').set_index('lid')
    lid = pd.Series(np.nonzero(Lf['first'].to_numpy())[0], index=Lf.mint[Lf['first']].to_numpy())
    li = lid.reindex(idx).to_numpy()
    log(f'detector rows with a link row: {np.isfinite(li).mean():.4f}')
    blocks.append(LX.reindex(li)[LKC + XTRA].reset_index(drop=True).astype(np.float32)); del LX
    base = FP + FAST + TRALL + ['c_w_known'] + NEW
    allc = base + LKC + XTRA
    Xm = np.empty((len(M), len(allc)), np.float32); c = 0
    for b in blocks:
        Xm[:, c:c + b.shape[1]] = b.to_numpy(np.float32); c += b.shape[1]
    assert c == len(allc)
    srs = A.s_rsr_sol.to_numpy()
    del blocks, A; gc.collect()
    M['fac'] = Lb.fac.reindex(idx).to_numpy(); M['rug'] = Lb.rug.reindex(idx).to_numpy(); M['ret'] = Lb.ret.reindex(idx).to_numpy()
    ci = {k: i for i, k in enumerate(allc)}
    VARS = {'OLD': base, 'LK': base + LKC, 'LT': base + LITE, 'LX': base + LKC + XTRA}
    VARS = {k: ([ci[x] for x in v], v) for k, v in VARS.items()}
    return M, Xm, srs, VARS

G = {}
def job(line):
    import lightgbm as lgb
    var, seed, d = line.split(); seed = int(seed)
    out = f'{OUT}/{var}_s{seed}_{d}.parquet'
    if os.path.exists(out): return line + ' exists'
    try: os.close(os.open(f'{P}/cache/dlock/{var}_s{seed}_{d}', os.O_CREAT | os.O_EXCL))
    except FileExistsError: return line + ' locked'
    t1 = time.time()
    M, Xm, srs, VARS = G['M'], G['Xm'], G['srs'], G['VARS']
    cols, names = VARS[var]; cols = np.array(cols); fs = names + ['s', 'margin']
    day = M.day.to_numpy(); alld = sorted(set(day))
    days = [x for x in alld if '2026-10-30' <= x <= d]
    try: Sc = f1_scores(seed, days).reindex(M.mint)
    except FileNotFoundError as e:
        os.remove(f'{P}/cache/dlock/{var}_s{seed}_{d}'); return line + f' WAIT {e}'
    s = Sc.s.to_numpy(np.float32); cut = Sc.cut.to_numpy(np.float32)
    y = M.fac.to_numpy(); popm = srs >= 8
    last = alld[alld.index(d) - 1]
    itr = np.nonzero(popm & (day < last))[0]; ite = np.nonzero(day == d)[0]
    Xtr = np.hstack([Xm[itr][:, cols], s[itr, None], (s - cut)[itr, None]])
    m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(Xtr, y[itr], feature_name=fs, free_raw_data=True), num_boost_round=ROUNDS)
    del Xtr
    T = M.loc[ite, ['mint', 'day', 'fac', 'rug', 'ret']].copy()
    T['p'] = m.predict(np.hstack([Xm[ite][:, cols], s[ite, None], (s - cut)[ite, None]]))
    json.dump(dict(zip(fs, m.feature_importance('gain').tolist())), open(f'{P}/cache/dimp/{var}_s{seed}_{d}.json', 'w'))
    T.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    return f'{line}: train {len(itr)} pos {int(np.nansum(y[itr]))} pred {len(ite)} {time.time()-t1:.0f}s'

def pending():
    out = []
    for line in open(sys.argv[1]):
        if not line.strip() or line.startswith('#'): continue
        var, k, d = line.split()
        if not os.path.exists(f'{OUT}/{var}_s{k}_{d}.parquet') and not os.path.exists(f'{P}/cache/dlock/{var}_s{k}_{d}'): out.append(line.strip())
    return out

if __name__ == '__main__':
    M, Xm, srs, VARS = load()
    log(f'loaded {len(M)} rows, matrix {Xm.shape} {Xm.nbytes/1e9:.2f} GB; fac {np.nanmean(M.fac):.4f}')
    G.update(M=M, Xm=Xm, srs=srs, VARS=VARS)
    ctx = mp.get_context('fork')
    while True:
        todo = pending()
        if not todo: break
        with ctx.Pool(int(os.environ.get('NPROC', 3)), maxtasksperchild=4) as pool:
            waits = 0
            for r in pool.imap(job, todo[:int(os.environ.get('NPROC', 3)) * 4]):
                log(r); waits += 'WAIT' in r
        if waits and waits == len(todo[:int(os.environ.get('NPROC', 3)) * 4]): time.sleep(60)
    log('all done')
