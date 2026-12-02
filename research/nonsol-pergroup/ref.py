"""REFERENCE = pooled model C (current non-SOL C picks, rule BASE). The stored day-D scores (nonsol-exits/scores/BASE/C_s<seed>_<D>)
come from a model we did not keep, so its scores on LAST (needed for a per-group cutoff) are re-created here with exactly
wf.py's C code (all-scope rows incl. SOL, FS + is_nonsol + qgroup_c, PARAMS, 300 rounds, train days < LAST).
Saves LAST's non-SOL scores (for per-group q98/q99 of the established rows) and D's non-SOL scores (checked against the stored
file: max |diff| logged; NTHREADS differs from the stored run's 4 -> only float summation order).
    python ref.py SEEDS        -> ref/C_s<seed>_<D>.parquet: mint, day, kind (last|d), s, qgroup, established
"""
import json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
import pyarrow.parquet as pq
R = '/root/aiden-bot/research/nonsol-pergroup'; E = '/root/aiden-bot/research/nonsol-exits'
PF = f'{E}/table.parquet'
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NTHREADS', 4)))
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
FS = FP + FAST
QG = ['SOL', 'TTWO', 'SPCX', 'PUMP', 'USDC', 'xStocks', 'memecoin-quote', 'other']
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)
def excl_idx(L):
    dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
    ok = ~dup & ~recre & ~L.gap.fillna(False).astype(bool) & L.ret.notna()
    return np.flatnonzero(ok.to_numpy())
seeds = [int(x) for x in sys.argv[1].split(',')]
T = pd.read_parquet(PF, columns=['mint', 'day', 'gap', 'ret', 'nonsol', 'qgroup', 'established'])
ix = excl_idx(T); T = T.iloc[ix].reset_index(drop=True)
fs = FS + ['is_nonsol', 'qgroup_c']
X = np.empty((len(ix), len(fs)), np.float64)
for j, c in enumerate(FS):
    X[:, j] = pq.read_table(PF, columns=[c]).column(c).to_numpy(zero_copy_only=False).astype(np.float64)[ix]
X[:, len(FS)] = T.nonsol.astype(float).to_numpy()
X[:, len(FS) + 1] = pd.Categorical(T.qgroup, categories=QG).codes.astype(float)
Y = T.ret.clip(-1, 1).to_numpy(); day_arr = T.day.to_numpy(); ns = T.nonsol.to_numpy()
days = sorted(T.day.unique()); oos = [d for d in days if '2026-10-30' <= d <= '2026-11-29']
os.makedirs(f'{R}/ref', exist_ok=True)
for seed in seeds:
    for D in oos:
        out = f'{R}/ref/C_s{seed}_{D}.parquet'
        if os.path.exists(out): continue
        last = days[days.index(D) - 1]; trm = day_arr < last
        m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(X[trm], Y[trm], feature_name=fs, categorical_feature=['qgroup_c']),
                      num_boost_round=300)
        lm = ns & (day_arr == last); dm = ns & (day_arr == D)
        a = T[lm][['mint', 'day', 'qgroup', 'established']].assign(kind='last', s=m.predict(X[lm]))
        b = T[dm][['mint', 'day', 'qgroup', 'established']].assign(kind='d', s=m.predict(X[dm]))
        st = pd.read_parquet(f'{E}/scores/BASE/C_s{seed}_{D}.parquet').set_index('mint').s
        diff = np.abs(b.s.to_numpy() - st.reindex(b.mint).to_numpy())
        # stored cut98 (pooled, all established non-SOL of LAST) re-derived from our LAST scores
        c98 = np.quantile(a.s[a.established], 0.98)
        sc98 = pd.read_parquet(f'{E}/scores/BASE/C_s{seed}_{D}.parquet').cut98.iloc[0]
        pd.concat([a, b], ignore_index=True).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
        log(f'C s{seed} {D}: train {int(trm.sum())}, D max|s-stored| {np.nanmax(diff):.2e} (n {len(b)}, miss {int(np.isnan(diff).sum())}), '
            f'pooled cut98 ours {c98:.5f} stored {sc98:.5f}')
        del m
log('done')
