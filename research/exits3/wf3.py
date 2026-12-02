"""Walk-forward F1 retrained on each TIGHT exit's own result (exits3). Same model as research/rugwave/wf.py variant F1 /
exits2/wf2.py (fp 81 + 16 FAST inputs, PARAMS, 300 rounds; day D: train days < D-1, cut = q98 of D-1), only y changes:
y = clip(ret_RULE, -1, 1) from sim3.py (launches without a recorded trade keep stored ret); launches in missing/corrupt relay
hours (cover.py) are dropped from training for non-STORED rules (as exits2). FAST inputs = cache/feats.parquet (exits3 rebuild,
100% equal to rugwave/feats.parquet to 25 Nov, extended to 29 Nov).
    python wf3.py prep                   -> cache/wf_X.npy (float64 matrix), cache/wf_meta.parquet
    python wf3.py RULE SEED [SEED ...]   -> cache/scores/<RULE>_s<seed>_<D>.parquet   (env DAYS=a..b, NT threads)
RULE = STORED (y = stored ret: must reproduce rugwave/scores/F1_*) or a sim3 code like t20s10h60.
"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
S = '/root/aiden-bot/research/exits3/cache'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
fs = FP + FAST
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

def prep():
    X = pd.read_parquet(f'{S}/feats.parquet', columns=['mint', 'recreated'] + FAST)
    X = X[~X.recreated].drop(columns='recreated').set_index('mint')
    parts = []; meta = []
    for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')):
        d = pd.read_parquet(f, columns=['mint', 'day', 'gap', 'ret'] + FP)
        meta.append(d[['mint', 'day', 'gap', 'ret']]); parts.append(d)
    M = pd.concat(meta, ignore_index=True)
    dup = M.mint.duplicated(keep='first'); recre = (M.mint.duplicated(keep=False) & ~dup).to_numpy()
    ok_all = (~dup).to_numpy() & ~recre & ~M.gap.fillna(False).astype(bool).to_numpy() & M.ret.notna().to_numpy()
    rows = []; off = 0
    for d in parts:
        n = len(d); okp = ok_all[off:off + n]; off += n
        d = d[okp]
        A = pd.concat([d[FP].reset_index(drop=True), X.reindex(d.mint).reset_index(drop=True)], axis=1)
        assert A[FAST[0]].notna().all()
        rows.append(A[fs].to_numpy(np.float64))
    Xm = np.vstack(rows); del rows, parts
    Mk = M[ok_all].reset_index(drop=True)[['mint', 'day', 'ret']]
    T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint'])
    Mk = Mk.merge(T, on='mint', how='left', validate='1:1')
    np.save(f'{S}/wf_X.npy', Xm); Mk.to_parquet(f'{S}/wf_meta.parquet')
    log(f'prep: {Xm.shape}, days {Mk.day.min()}..{Mk.day.max()}')

def run(rule, seeds):
    import lightgbm as lgb
    PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
    os.makedirs(f'{S}/scores', exist_ok=True)
    Xm = np.load(f'{S}/wf_X.npy', mmap_mode='r')
    Mk = pd.read_parquet(f'{S}/wf_meta.parquet')
    y = Mk.ret.to_numpy(np.float64)
    keep = np.ones(len(Mk), bool)
    if rule != 'STORED':
        SM = pd.concat([pd.read_parquet(f, columns=['mid', f'ret_{rule}']) for f in sorted(glob.glob(f'{S}/sim/*.parquet'))])
        r = Mk[['mid']].merge(SM, on='mid', how='left')[f'ret_{rule}'].to_numpy()
        log(f'{rule}: sim ret for {np.isfinite(r).mean()*100:.2f}% of rows')
        CV = pd.read_parquet(f'{S}/cover.parquet')
        keep = Mk[['mid']].merge(CV, on='mid', how='left').covered.fillna(False).to_numpy(bool)
        y = np.where(np.isfinite(r), r, y)
        log(f'{rule}: dropping {(~keep).sum()} rows in uncovered relay hours from training')
    y = np.clip(y, -1, 1)
    mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy()
    days = sorted(set(day))
    a, b = os.environ.get('DAYS', '2026-10-30..2026-11-29').split('..')
    oos = [d for d in days if a <= d <= b]
    log(f'{rule}: {len(fs)} inputs, {len(y)} rows, OOS {oos[0]}..{oos[-1]}')
    for seed in seeds:
        for D in oos:
            out = f'{S}/scores/{rule}_s{seed}_{D}.parquet'
            if os.path.exists(out): continue
            last = days[days.index(D) - 1]
            itr = np.nonzero((day < last) & keep)[0]; icu = np.nonzero((day == last) & keep)[0]; ite = np.nonzero(day == D)[0]
            ds = lgb.Dataset(np.asarray(Xm[itr]), y[itr], feature_name=fs)
            m = lgb.train({**PARAMS, 'seed': seed}, ds, num_boost_round=300); del ds
            pc = m.predict(np.asarray(Xm[icu])); cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
            st = m.predict(np.asarray(Xm[ite]))
            pd.DataFrame({'mint': mint[ite], 'day': D, 's': st, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
            os.replace(out + '.tmp', out)
            log(f'{rule} seed {seed} {D}: train {len(itr)} rows (..{last}), cut {cut:.5f}, picks {(st >= cut).sum()}')
            del m
    log('done')

if __name__ == '__main__':
    if sys.argv[1] == 'prep': prep()
    else: run(sys.argv[1], [int(x) for x in sys.argv[2:]])
