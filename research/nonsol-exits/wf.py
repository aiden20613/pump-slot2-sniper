"""Walk-forward F1 on NON-SOL launches retrained on each exit rule's own result (copy of research/nonsol-live/wf.py,
variants B and C; ONLY the target changes: y = clip(ret_RULE, -1, 1) from sim/<day>.parquet for every training row,
SOL rows of the pooled variant C included; rule 'BASE' = the stored engine ret = exactly nonsol-live/wf.py).
Same rows (gap / re-created / NaN stored ret excluded, first copy of a mint), daily.py PARAMS (num_threads 4), 300 rounds,
day D: train on days < LAST = D-1, cutoffs q98/q99/q99.5/q99.8/q99.9 of LAST's ESTABLISHED non-SOL scores.
NTHREADS env (default 4 = nonsol-live): retrains run as 2 processes x 2 threads (LightGBM thread count only changes
float summation order). Fixed picks (rule BASE) for 10-30..11-24 = the nonsol-live scores (import_base.py).
    python wf.py RULE[,RULE..] VARIANT[,VARIANT..] SEED [SEED ..]      (VARIANT B, C, Bsh, Csh = y shuffled within day)
 -> scores/<RULE>/<V>_s<seed>_<D>.parquet: mint, day, s, cut98, cut99, cut995, cut998, cut999 (D's non-SOL rows)
"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
R = '/root/aiden-bot/research/nonsol-exits'
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NTHREADS', 4)))
ROUNDS = 300
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
FS = FP + FAST
QG = ['SOL', 'TTWO', 'SPCX', 'PUMP', 'USDC', 'xStocks', 'memecoin-quote', 'other']
FIRST_OOS, LAST_OOS = os.environ.get('FIRST_OOS', '2026-10-30'), os.environ.get('LAST_OOS', '2026-11-29')
QS = (('98', 0.98), ('99', 0.99), ('995', 0.995), ('998', 0.998), ('999', 0.999))
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

def excl_idx(L):
    """positions (in table order) of the rows wf.py trains on: first copy of a mint, not re-created later, no gap, ret known."""
    dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
    ok = ~dup & ~recre & ~L.gap.fillna(False).astype(bool) & L.ret.notna()
    return np.flatnonzero(ok.to_numpy())

rules = sys.argv[1].split(','); variants = sys.argv[2].split(','); seeds = [int(x) for x in sys.argv[3:]]
# memory-lean load (= nonsol-live/wf.py's excl + DataFrame, as one float64 matrix; checked by the BASE_parity run)
import pyarrow.parquet as pq
pf = f'{R}/table.parquet'
T = pd.read_parquet(pf, columns=['mint', 'day', 'gap', 'ret', 'nonsol', 'qgroup', 'established'])
ix = excl_idx(T); T = T.iloc[ix].reset_index(drop=True)
FSC = FS + ['is_nonsol', 'qgroup_c']
X = np.empty((len(ix), len(FSC)), np.float64)
for j, c in enumerate(FS):
    X[:, j] = pq.read_table(pf, columns=[c]).column(c).to_numpy(zero_copy_only=False).astype(np.float64)[ix]
X[:, len(FS)] = T.nonsol.astype(float).to_numpy()
X[:, len(FS) + 1] = pd.Categorical(T.qgroup, categories=QG).codes.astype(float)
sim_rules = [r for r in rules if not r.startswith('BASE')]   # BASE / BASE_parity = stored ret
if sim_rules:
    S = pd.concat([pd.read_parquet(f, columns=['mint', 't0'] + [f'ret_{r}' for r in sim_rules]) for f in sorted(glob.glob(f'{R}/sim/*.parquet'))])
    S = S.sort_values('t0', kind='stable').drop_duplicates('mint', keep='first').drop(columns='t0')
    T = T.merge(S, on='mint', how='left', validate='1:1')
    for r in sim_rules:
        miss = T[f'ret_{r}'].isna()
        assert miss.mean() < 1e-3, (r, miss.sum())
        T.loc[miss, f'ret_{r}'] = T.ret[miss]
    log(f'sim ret attached for {sim_rules}')
Y = {r: (T.ret if r.startswith('BASE') else T[f'ret_{r}']).clip(-1, 1).to_numpy() for r in rules}
log(f'all-scope rows {len(T)} (non-SOL {int(T.nonsol.sum())}, established {int(T.established.sum())}); rules {rules}; '
    + ', '.join(f'{r} mean y NS {Y[r][T.nonsol.to_numpy()].mean():+.4f}' for r in rules))
days = sorted(T.day.unique()); oos = [d for d in days if FIRST_OOS <= d <= LAST_OOS]
day_arr = T.day.to_numpy()

def shuffled(y, d, seed):
    rng = np.random.default_rng(seed + 1000)
    y = y.copy()
    for dd in np.unique(d):
        ix = np.where(d == dd)[0]; y[ix] = y[rng.permutation(ix)]
    return y

for seed in seeds:
    for v in variants:
        base = v[:-2] if v.endswith('sh') else v
        sh = v.endswith('sh')
        fs = FS + (['is_nonsol', 'qgroup_c'] if base == 'C' else [])
        nf = len(fs)
        for r in rules: os.makedirs(f'{R}/scores/{r}', exist_ok=True)
        for D in oos:
            todo = [r for r in rules if not os.path.exists(f'{R}/scores/{r}/{v}_s{seed}_{D}.parquet')]
            if not todo: continue
            last = days[days.index(D) - 1]
            src = T.nonsol.to_numpy() if base == 'B' else np.ones(len(T), bool)
            trm = src & (day_arr < last)
            tr = X[trm, :nf]
            nlm = ((T.day == last) & T.established).to_numpy(); ndm = ((T.day == D) & T.nonsol).to_numpy()
            nd = T[ndm]
            for r in todo:
                y = Y[r][trm]
                if sh: y = shuffled(y, day_arr[trm], seed)
                ds = lgb.Dataset(tr, y, feature_name=fs, categorical_feature=['qgroup_c'] if base == 'C' else 'auto', free_raw_data=True)
                m = lgb.train({**PARAMS, 'seed': seed}, ds, num_boost_round=ROUNDS)
                snl = m.predict(X[nlm, :nf])
                cuts = {f'cut{k}': float(np.quantile(snl, q)) for k, q in QS}
                s = m.predict(X[ndm, :nf])
                out = f'{R}/scores/{r}/{v}_s{seed}_{D}.parquet'
                pd.DataFrame({'mint': nd.mint.values, 'day': D, 's': s, **cuts}).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
                log(f'{r} {v} s{seed} {D}: train {int(trm.sum())} rows (..{last} excl), cut98 {cuts["cut98"]:.5f} (LAST est {int(nlm.sum())}), '
                    f'picks q98 {(s >= cuts["cut98"]).sum()} q99.8 {(s >= cuts["cut998"]).sum()}')
                del m, ds
            del tr
log('done')
