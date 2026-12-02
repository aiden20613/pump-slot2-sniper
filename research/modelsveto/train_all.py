"""Rug model 'full' (rugmodel/train.py, unchanged rule) retrained per F1 seed/day and applied to ALL launches of the day.

Training rows for day D, seed k: F1 seed k's candidates (F1 score >= day q90, or picks) on days < D with a result,
label rug = ret < -0.4; inputs = fp 81 + F1 fast 16 + s, margin (F1 seed k's s - cut) + 34 burst/creator + 25 wallet.
Prediction: every launch of D with its F1 seed-k score/margin (most are outside the training distribution: flagged f1cand).
    python train_all.py SEED [SEED ...]
Writes scratch/modelsveto/preds/full_s<seed>.parquet: mint, day, p, f1cand (F1 q90 candidate or pick of that seed), s, margin
"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb

S = '/root/.hermes/cache/scratch/rugmodel'; O = '/root/.hermes/cache/scratch/modelsveto'
RW = '/root/aiden-bot/research/rugwave'
os.makedirs(f'{O}/preds', exist_ok=True)
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
FIRST = '2026-11-02'
PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=50, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2)
ROUNDS = 300
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

C = pd.read_parquet(f'{O}/cands.parquet')
R = pd.read_parquet(f'{O}/rm_feats_all.parquet')
F1C = R[['mint', 'f1cand']]; R = R.drop(columns='f1cand')
mints = set(R.mint)
L = pd.concat([pd.read_parquet(f, columns=['mint', 'day'] + FP) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
               if f[-18:-8] >= '2026-10-29'], ignore_index=True)
X = pd.read_parquet(f'{S}/feats.parquet', columns=['mint', 'recreated'] + FAST)
X = X[~X.recreated].drop(columns='recreated')
L = L[L.mint.isin(mints)].drop_duplicates('mint', keep='first')
X = X[X.mint.isin(mints)].drop_duplicates('mint', keep='first')
R = R.merge(L, on='mint', how='left', validate='1:1').merge(X, on='mint', how='left', validate='1:1')
LAB = ['rug', 'rug_burst', 'okres', 'nm_pm10', 'mint', 'day']
RMF = [c for c in R.columns if c not in LAB and c not in FP and c not in FAST]
WAL = [c for c in RMF if c.startswith('fw_') or c == 'eb_n']
BUR = [c for c in RMF if c not in WAL]
SC = ['s', 'margin']
fs = FP + FAST + SC + BUR + WAL
log(f'{len(BUR)} burst + {len(WAL)} wallet inputs; total {len(fs)}')
for seed in [int(x) for x in sys.argv[1:]]:
    out = f'{O}/preds/full_s{seed}.parquet'
    if os.path.exists(out): continue
    D = C[C.seed == seed].merge(R.drop(columns='day'), on='mint', how='left', validate='m:1')
    D['margin'] = D.s - D.cut
    # all-launch scoring frame: F1 seed scores for every launch of the day
    A = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{RW}/scores/F1_s{seed}_*.parquet')) +
                   sorted(glob.glob(f'{S}/scores/F1_s{seed}_*.parquet'))]).drop_duplicates('mint', keep='last')
    A = A[A.day >= FIRST][['mint', 'day', 's', 'cut']].merge(R.drop(columns='day'), on='mint', how='inner', validate='1:1')
    A['margin'] = A.s - A.cut
    oos = sorted(d for d in D.day.unique() if d >= FIRST)
    P = []
    for d in oos:
        tr = D[(D.day < d) & D.cand & D.okres]
        te = A[A.day == d]
        m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(tr[fs], tr['rug']), num_boost_round=ROUNDS)
        P.append(pd.DataFrame({'seed': seed, 'mint': te.mint.values, 'day': d, 'p': m.predict(te[fs]), 's': te.s.values,
                               'margin': te.margin.values}))
        log(f'seed {seed} {d}: train {len(tr)}, scored {len(te)}')
    P = pd.concat(P)
    cs = set(C[(C.seed == seed) & (C.cand | C.pick)].mint)
    P['f1cand'] = P.mint.isin(cs)
    P.to_parquet(out)
log('done')
