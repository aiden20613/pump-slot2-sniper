"""Per-quote-group F1 models (PAPER research). Copy of research/nonsol-exits/wf.py's loop, but each quote group gets its own model.
Rows = wf.py's (first copy of a mint, not re-created, no gap, ret known), non-SOL, qgroup == G. y = clip(ret, -1, 1) (stored live
exit +30/-20/120 s). Trading day D: LAST = previous table day; train on G's rows with day < LAST; cut98/cut99 = quantiles of the
model's scores on LAST's ESTABLISHED rows of G (n_last stored; eval skips D when n_last < 200); D's rows of G scored.
Variants: G1 = wf.py PARAMS 300 rounds, FP+FAST; G2 = small-data params 200 rounds; G3 = G2 on FAST + top-20 fp by gain
(pooled C-style model on days < 2026-10-30, seed 11 -> top20.json). Suffix 'sh' = y shuffled within day (wf.py's shuffled()).
    python groups.py VARIANTS SEEDS GROUPS     e.g. python groups.py G1,G2,G3 11 PUMP,xStocks,SPCX,TTWO,other
 -> scores/<V>_s<seed>_<G>.parquet: mint, day, s, cut98, cut99, n_last
"""
import json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
import pyarrow.parquet as pq
R = '/root/aiden-bot/research/nonsol-pergroup'
PF = '/root/aiden-bot/research/nonsol-exits/table.parquet'
NT = int(os.environ.get('NTHREADS', 4))
P1 = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=NT)
P2 = {**P1, 'num_leaves': 15, 'min_data_in_leaf': 100, 'lambda_l2': 20.0, 'feature_fraction': 0.7}
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
FS = FP + FAST
QG = ['SOL', 'TTWO', 'SPCX', 'PUMP', 'USDC', 'xStocks', 'memecoin-quote', 'other']
FIRST_OOS, LAST_OOS = '2026-10-30', '2026-11-29'
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

def excl_idx(L):
    dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
    ok = ~dup & ~recre & ~L.gap.fillna(False).astype(bool) & L.ret.notna()
    return np.flatnonzero(ok.to_numpy())

def shuffled(y, d, seed):
    rng = np.random.default_rng(seed + 1000); y = y.copy()
    for dd in np.unique(d):
        ix = np.where(d == dd)[0]; y[ix] = y[rng.permutation(ix)]
    return y

variants = sys.argv[1].split(','); seeds = [int(x) for x in sys.argv[2].split(',')]; groups = sys.argv[3].split(',')
A = pd.read_parquet(PF, columns=['mint', 'day', 'gap', 'ret', 'nonsol', 'qgroup', 'established'])
ix = excl_idx(A); A = A.iloc[ix].reset_index(drop=True)
days = sorted(A.day.unique()); oos = [d for d in days if FIRST_OOS <= d <= LAST_OOS]

# ---- top-20 fp inputs by gain from a pooled C-style model on days < FIRST_OOS (no leak into any trading day)
tf = f'{R}/top20.json'
if any(v.startswith('G3') for v in variants) and not os.path.exists(tf):
    pre = np.flatnonzero((A.day < FIRST_OOS).to_numpy())
    Xp = np.empty((len(pre), len(FS) + 2), np.float64)
    for j, c in enumerate(FS):
        Xp[:, j] = pq.read_table(PF, columns=[c]).column(c).to_numpy(zero_copy_only=False).astype(np.float64)[ix][pre]
    Xp[:, len(FS)] = A.nonsol.to_numpy()[pre].astype(float)
    Xp[:, len(FS) + 1] = pd.Categorical(A.qgroup.iloc[pre], categories=QG).codes.astype(float)
    fsc = FS + ['is_nonsol', 'qgroup_c']
    m = lgb.train({**P1, 'seed': 11}, lgb.Dataset(Xp, A.ret.clip(-1, 1).to_numpy()[pre], feature_name=fsc,
                                                    categorical_feature=['qgroup_c']), num_boost_round=300)
    g = pd.Series(m.feature_importance('gain'), index=fsc)
    top = g[FP].sort_values(ascending=False).head(20)
    json.dump({'rows': int(len(pre)), 'days': f'..{FIRST_OOS} excl', 'top20': list(top.index),
               'gain': {k: float(v) for k, v in top.items()}, 'gain_rank_all': list(g.sort_values(ascending=False).index[:40])},
              open(tf, 'w'), indent=1)
    log(f'top20 from pooled model on {len(pre)} rows: {list(top.index)}')
    del Xp, m
TOP20 = json.load(open(tf))['top20'] if os.path.exists(tf) else []

ns = A.nonsol.to_numpy()
keep = np.flatnonzero(ns & A.qgroup.isin(groups).to_numpy())
X = np.empty((len(keep), len(FS)), np.float64)
for j, c in enumerate(FS):
    X[:, j] = pq.read_table(PF, columns=[c]).column(c).to_numpy(zero_copy_only=False).astype(np.float64)[ix][keep]
T = A.iloc[keep].reset_index(drop=True); del A
Y = T.ret.clip(-1, 1).to_numpy(); day_arr = T.day.to_numpy(); qg = T.qgroup.to_numpy(); est = T.established.to_numpy(bool)
log(f'non-SOL rows of {groups}: {len(T)}; ' + ', '.join(f'{g} {int((qg == g).sum())}/est {int((est & (qg == g)).sum())}' for g in groups))
os.makedirs(f'{R}/scores', exist_ok=True)

for seed in seeds:
    for v in variants:
        base = v[:-2] if v.endswith('sh') else v; sh = v.endswith('sh')
        params = P1 if base == 'G1' else P2; rounds = 300 if base == 'G1' else 200
        fs = FS if base in ('G1', 'G2') else FAST + TOP20
        cols = [FS.index(c) for c in fs]
        for G in groups:
            out = f'{R}/scores/{v}_s{seed}_{G}.parquet'
            if os.path.exists(out): continue
            gm = qg == G; res = []; tg = time.time()
            for D in oos:
                last = days[days.index(D) - 1]
                trm = gm & (day_arr < last); nlm = gm & (day_arr == last) & est; ndm = gm & (day_arr == D)
                y = Y[trm]
                if sh: y = shuffled(y, day_arr[trm], seed)
                m = lgb.train({**params, 'seed': seed}, lgb.Dataset(X[np.ix_(trm, cols)], y, feature_name=fs), num_boost_round=rounds)
                snl = m.predict(X[np.ix_(nlm, cols)]) if nlm.any() else np.array([np.inf])
                c98, c99 = float(np.quantile(snl, 0.98)), float(np.quantile(snl, 0.99))
                s = m.predict(X[np.ix_(ndm, cols)]) if ndm.any() else np.array([])
                res.append(pd.DataFrame({'mint': T.mint.values[ndm], 'day': D, 's': s, 'cut98': c98, 'cut99': c99, 'n_last': int(nlm.sum()),
                                         'n_train': int(trm.sum())}))
            pd.concat(res, ignore_index=True).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
            log(f'{v} s{seed} {G}: {len(oos)} days, train rows {int((gm & (day_arr < oos[-2])).sum())} (last), {time.time()-tg:.0f}s')
log('done')
