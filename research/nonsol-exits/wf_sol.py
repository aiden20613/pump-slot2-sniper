"""SOL F1 comparison for the extra days 2026-11-25..11-29 (copy of research/nonsol-live/wf.py variant A's SOL part = the
live learner learner/f1_daily.py: pipeline/launches SOL rows, SOL-only FAST inputs, y = clip(stored ret), cut = q98/q99
of LAST's SOL scores). 10-30..11-24 are read from research/nonsol-live/scores/A_s*_*.parquet (set == 'SOL').
    python wf_sol.py fast            -> sol_fast.parquet (FAST over pipeline/launches 10-09..11-29, f1_daily.fast_inputs)
    python wf_sol.py train SEED ..   -> scores_sol/A_s<seed>_<D>.parquet  (D = 11-25..11-29)
"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/learner')
R = '/root/aiden-bot/research/nonsol-exits'
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=4)
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
FS = FP + FAST
LAST_OOS = '2026-11-29'
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)
PF = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if '2026-10-09' <= os.path.basename(f)[:10] <= LAST_OOS]
if sys.argv[1] == 'fast':
    from f1_daily import fold, fast_inputs
    P = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'name', 'symbol', 'ret', 'secs', 'gap', 'day']) for f in PF], ignore_index=True)
    P['recreated'] = P.mint.duplicated(keep='first')
    P['k_nm'] = P.name.map(fold); P['k_sy'] = P.symbol.map(fold)
    FSx = fast_inputs(P)
    pd.concat([P[['mint', 'day', 'recreated']], FSx], axis=1).to_parquet(f'{R}/sol_fast.parquet')
    old = pd.read_parquet('/root/aiden-bot/research/nonsol-live/sol_fast.parquet')
    new = pd.read_parquet(f'{R}/sol_fast.parquet').iloc[:len(old)]
    eq = all(((old[c] == new[c]) | (old[c].isna() & new[c].isna())).all() for c in old.columns)
    log(f'wrote sol_fast.parquet ({len(P)} rows); first {len(old)} rows identical to nonsol-live/sol_fast.parquet: {eq}')
    sys.exit()
seeds = [int(x) for x in sys.argv[2:]]
os.makedirs(f'{R}/scores_sol', exist_ok=True)
def excl(L):
    dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
    L = L[~dup].reset_index(drop=True); recre = recre[~dup].reset_index(drop=True)
    ok = (~L.gap.fillna(False).astype(bool) & ~recre & L.ret.notna()).to_numpy()
    L = L[ok].reset_index(drop=True); L['y'] = L.ret.clip(-1, 1); return L
P = pd.concat([pd.read_parquet(f, columns=['mint', 'day', 'gap', 'ret'] + FP) for f in PF], ignore_index=True)
X = pd.read_parquet(f'{R}/sol_fast.parquet'); X = X[~X.recreated].drop(columns=['recreated', 'day'])
P = excl(P).merge(X, on='mint', how='left', validate='1:1'); assert P[FAST[0]].notna().all()
days = sorted(P.day.unique())
for seed in seeds:
    for D in [d for d in days if '2026-11-25' <= d <= LAST_OOS]:
        out = f'{R}/scores_sol/A_s{seed}_{D}.parquet'
        if os.path.exists(out): continue
        last = days[days.index(D) - 1]; tr = P[P.day < last]
        m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(tr[FS], tr.y.to_numpy(), free_raw_data=True), num_boost_round=300)
        sl = m.predict(P.loc[P.day == last, FS]); pdd = P[P.day == D]
        S = pd.DataFrame({'mint': pdd.mint.values, 'set': 'SOL', 's': m.predict(pdd[FS]), 'day': D,
                          'cut_sol98': float(np.quantile(sl, 0.98)), 'cut_sol99': float(np.quantile(sl, 0.99))})
        S.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
        log(f'SOL F1 s{seed} {D}: train {len(tr)}, picks {(S.s >= S.cut_sol98).sum()}')
log('done')
