# COPY for the live check (outputs in scratch/rugmodel_live)
"""Walk-forward rug-factory classifier P(rug) for F1 candidates.

Training rows for trading day D (per F1 seed): that seed's candidates (F1 score >= its day's q90) on days
2026-10-30 .. D-1 with a known result; label rug = ret < -0.4 (variant 'burstlab': rug AND >= 2 other same-name launches
within +-10 min). LightGBM binary, retrained from scratch every day, seed = F1 seed.
Predicts every candidate and every pick (score >= cut) of day D. First rug-model day: 2026-11-02 (3 training days).
    python train.py SEED [SEED ...]
Writes scratch/rugmodel/preds/<variant>_s<seed>.parquet and imp/<variant>_s<seed>.parquet.
"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb

S = '/root/.hermes/cache/scratch/rugmodel'; O = '/root/.hermes/cache/scratch/rugmodel_live'
os.makedirs(f'{O}/imp', exist_ok=True)
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
FIRST = '2026-11-02'
PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=50, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2)
ROUNDS = 300
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

SFX = os.environ.get('SFX', '')
os.makedirs(f'{O}/preds{SFX}', exist_ok=True)
C = pd.read_parquet(f'{O}/cands{SFX}.parquet')
R = pd.read_parquet(f'{O}/rm_feats{SFX}.parquet')
mints = set(R.mint)
L = pd.concat([pd.read_parquet(f, columns=['mint'] + FP) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
               if f[-18:-8] >= '2026-10-29'], ignore_index=True)
X = pd.read_parquet(f'{S}/feats.parquet', columns=['mint', 'recreated'] + FAST)
X = X[~X.recreated].drop(columns='recreated')
if SFX == '27':
    L = pd.concat([L, pd.read_parquet(f'{O}/nov27_launches.parquet', columns=['mint'] + FP)], ignore_index=True)
    X = pd.concat([X, pd.read_parquet(f'{O}/nov27_picks.parquet', columns=['mint'] + FAST)], ignore_index=True)
L = L[L.mint.isin(mints)].drop_duplicates('mint', keep='first')
X = X[X.mint.isin(mints)].drop_duplicates('mint', keep='first')
R = R.merge(L, on='mint', how='left', validate='1:1').merge(X, on='mint', how='left', validate='1:1')
LAB = ['rug', 'rug_burst', 'okres', 'nm_pm10', 'mint']
RMF = [c for c in R.columns if c not in LAB and c not in FP and c not in FAST]
WAL = [c for c in RMF if c.startswith('fw_') or c == 'eb_n']
BUR = [c for c in RMF if c not in WAL]
SC = ['s', 'margin']
VARS = {'full': (FP + FAST + SC + BUR + WAL, 'rug'), 'nowal': (FP + FAST + SC + BUR, 'rug'),
        'burstlab': (FP + FAST + SC + BUR + WAL, 'rug_burst'), 'sonly': (SC, 'rug'), 'f1in': (FP + FAST + SC, 'rug')}
log(f'rug-model inputs: {len(BUR)} burst/creator {BUR}; {len(WAL)} wallet {WAL}')
only = os.environ.get('VARS')
for seed in [int(x) for x in sys.argv[1:]]:
    D = C[C.seed == seed].merge(R, on='mint', how='left', validate='m:1')
    D['margin'] = D.s - D.cut
    days = sorted(D.day.unique()); oos = [d for d in days if d >= os.environ.get('FIRST', FIRST)]
    for vn, (fs, lab) in VARS.items():
        if only and vn not in only.split(','): continue
        out = f'{O}/preds{SFX}/{vn}_s{seed}.parquet'
        if os.path.exists(out): continue
        P, I = [], []
        for d in oos:
            tr = D[(D.day < d) & D.cand & D.okres]
            te = D[D.day == d]
            m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(tr[fs], tr[lab]), num_boost_round=ROUNDS)
            P.append(pd.DataFrame({'variant': vn, 'seed': seed, 'mint': te.mint.values, 'day': d, 'p': m.predict(te[fs]),
                                   'cand': te.cand.values, 'pick': te.pick.values, 'rug': te.rug.values, 'okres': te.okres.values}))
            g = pd.Series(m.feature_importance('gain'), index=fs)
            I.append(pd.DataFrame({'variant': vn, 'seed': seed, 'day': d, 'feat': fs, 'gain': (g / g.sum()).values}))
        pd.concat(P).to_parquet(out); pd.concat(I).to_parquet(f'{O}/imp/{vn}_s{seed}.parquet')
        log(f'seed {seed} {vn}: {len(fs)} inputs, last train {len(tr)} rows (rug share {tr[lab].mean():.3f})')
log('done')
