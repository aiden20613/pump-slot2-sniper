"""Copy of wf.py that also stores tighter cutoffs (q99.5 / q99.8 / q99.9 of LAST's established non-SOL scores) in scores_tight/."""
"""Walk-forward of the live F1 rule (research/rugmem/wf.py F1 = learner/f1_daily.py) on NON-SOL launches.

For trading day D: LAST = the previous day; train on days < LAST (gap / re-created / NaN ret excluded, first copy of a
mint kept), y = clip(ret, -1, 1), daily.py PARAMS (num_threads 4), 300 rounds, seed s; cutoffs from LAST's scores.
Variants (features = fp's 81 + 16 FAST):
  A  LIVE-AS-IS: trained on the live pipeline's SOL rows (pipeline/launches + SOL-only FAST = the live learner).
     Scores: LAST SOL rows -> cut_sol (q98/q99, what the live bot uses), D SOL rows (= SOL F1 walk-forward),
     LAST non-SOL established rows -> cut (q98/q99), D non-SOL rows.
  B  NON-SOL TRAINED: trained on the --scope all table's non-SOL rows; cut from LAST's non-SOL established rows.
  C  POOLED: --scope all SOL + non-SOL rows, + is_nonsol + qgroup (categorical); cut from LAST's non-SOL established.
  <V>sh: the same with y shuffled within each training day (leak control).
Writes scores/<V>_s<seed>_<D>.parquet: mint, day, set (SOL / NS), s, cut98, cut99 (+ cut_sol98, cut_sol99 for A).
    python wf.py VARIANT[,VARIANT..] SEED [SEED ..]
"""
import json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
R = '/root/aiden-bot/research/nonsol-live'
os.makedirs(f'{R}/scores_tight', exist_ok=True)
os.makedirs(f'{R}/scores', exist_ok=True)
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=4)
ROUNDS = 300
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
FS = FP + FAST
QG = ['SOL', 'TTWO', 'SPCX', 'PUMP', 'USDC', 'xStocks', 'memecoin-quote', 'other']
FIRST_OOS, LAST_OOS = '2026-10-30', '2026-11-24'
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

def excl(L):
    dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
    L = L[~dup].reset_index(drop=True); recre = recre[~dup].reset_index(drop=True)
    ok = (~L.gap.fillna(False).astype(bool) & ~recre & L.ret.notna()).to_numpy()
    L = L[ok].reset_index(drop=True)
    L['y'] = L.ret.clip(-1, 1)
    return L

variants = sys.argv[1].split(','); seeds = [int(x) for x in sys.argv[2:]]
T = excl(pd.read_parquet(f'{R}/table.parquet', columns=['mint', 'day', 'gap', 'ret', 'nonsol', 'qgroup', 'established'] + FS))
T['is_nonsol'] = T.nonsol.astype(float)
T['qgroup_c'] = pd.Categorical(T.qgroup, categories=QG).codes.astype(float)
log(f'all-scope rows {len(T)} (non-SOL {int(T.nonsol.sum())}, established {int(T.established.sum())})')
if any(v.startswith('A') for v in variants):
    import glob
    P = pd.concat([pd.read_parquet(f, columns=['mint', 'day', 'gap', 'ret'] + FP)
                   for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
                   if '2026-10-09' <= os.path.basename(f)[:10] <= LAST_OOS], ignore_index=True)
    X = pd.read_parquet(f'{R}/sol_fast.parquet')
    X = X[~X.recreated].drop(columns=['recreated', 'day'])
    P = excl(P).merge(X, on='mint', how='left', validate='1:1')
    assert P[FAST[0]].notna().all()
    log(f'pipeline SOL rows {len(P)}')
days = sorted(T.day.unique()); oos = [d for d in days if FIRST_OOS <= d <= LAST_OOS]

def shuffled(tr, seed):
    rng = np.random.default_rng(seed + 1000)
    y = tr.y.to_numpy().copy(); d = tr.day.to_numpy()
    for dd in np.unique(d):
        ix = np.where(d == dd)[0]; y[ix] = y[rng.permutation(ix)]
    return y

for seed in seeds:
    for v in variants:
        base = v[:-2] if v.endswith('sh') else v
        sh = v.endswith('sh')
        fs = FS + (['is_nonsol', 'qgroup_c'] if base == 'C' else [])
        for D in oos:
            out = f'{R}/scores_tight/{v}_s{seed}_{D}.parquet'
            if os.path.exists(out): continue
            last = days[days.index(D) - 1]
            if base == 'A':
                src = P
            elif base == 'B':
                src = T[T.nonsol]
            else:
                src = T
            tr = src[src.day < last]
            y = shuffled(tr, seed) if sh else tr.y.to_numpy()
            ds = lgb.Dataset(tr[fs], y, categorical_feature=['qgroup_c'] if base == 'C' else 'auto', free_raw_data=True)
            m = lgb.train({**PARAMS, 'seed': seed}, ds, num_boost_round=ROUNDS)
            nl = T[(T.day == last) & T.established]
            snl = m.predict(nl[fs])
            c98, c99 = float(np.quantile(snl, 0.98)), float(np.quantile(snl, 0.99)); tq = {f'cut{k}': float(np.quantile(snl, q)) for k, q in (('995', 0.995), ('998', 0.998), ('999', 0.999))}
            nd = T[(T.day == D) & T.nonsol]
            res = [pd.DataFrame({'mint': nd.mint.values, 'set': 'NS', 's': m.predict(nd[fs])})]
            extra = {}
            if base == 'A':
                sl = m.predict(P.loc[P.day == last, fs])
                extra = dict(cut_sol98=float(np.quantile(sl, 0.98)), cut_sol99=float(np.quantile(sl, 0.99)))
                pdd = P[P.day == D]
                res.append(pd.DataFrame({'mint': pdd.mint.values, 'set': 'SOL', 's': m.predict(pdd[fs])}))
            S = pd.concat(res, ignore_index=True).assign(day=D, cut98=c98, cut99=c99, **tq, **extra)
            S.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
            ns = S[S.set == 'NS']
            log(f'{v} s{seed} {D}: train {len(tr)} rows (..{tr.day.max()}), cut98 {c98:.5f} (LAST est {len(nl)}), NS picks '
                f'{(ns.s >= c98).sum()}' + (f', sol cut98 {extra["cut_sol98"]:.5f}, SOL picks {((S.set == "SOL") & (S.s >= extra["cut_sol98"])).sum()}' if extra else ''))
            if seed == 22 and D == oos[-1] and not sh:
                imp = pd.Series(m.feature_importance('gain'), index=fs).sort_values(ascending=False)
                imp.to_csv(f'{R}/importance_{v}.csv')
            del m, ds
log('done')
