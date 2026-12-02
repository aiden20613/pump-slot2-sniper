"""Separate walk-forward rug classifier P(rug = ret < -0.4) on F1 / A candidates (design of research/rugmodel/train.py).
Training rows for trading day D (per score seed): candidates (score >= that day's own q90) on score days 30 Oct .. D-1 with a
known result; LightGBM binary (rugmodel PARAMS), retrained daily, seed = score seed. First active day 2 Nov.
Predicts every pick (score >= cut) of day D.
    python rc.py SRC SEED [SEED ...]     SRC = F1 (rugwave scores <= 25 Nov + S/scores 26-27 Nov) | A
Variants: rcT (F1 inputs + all traces + s, margin), rc0 (F1 inputs + s, margin; no traces).
Writes S/rc/<SRC>_<variant>_s<seed>.parquet (mint, day, p, pick, rug, okres) + imp.
"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/factory')
from wf import FP, FAST, TRALL, S
RW = '/root/aiden-bot/research/rugwave/scores'
os.makedirs(f'{S}/rc', exist_ok=True)
FIRST = '2026-11-02'
PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=50, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
ROUNDS = 300
DAYS = pd.date_range('2026-10-30', '2026-11-28').strftime('%Y-%m-%d').tolist()
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)
def scores(src, seed):
    fl = []
    for d in DAYS:
        f = f'{RW}/F1_s{seed}_{d}.parquet' if (src == 'F1' and d <= '2026-11-25') else f'{S}/scores/{src}_s{seed}_{d}.parquet'
        fl.append(pd.read_parquet(f))
    return pd.concat(fl, ignore_index=True)
if __name__ == '__main__':
    src = sys.argv[1]; seeds = [int(x) for x in sys.argv[2:]]
    L = pd.concat([pd.read_parquet(f, columns=['mint', 'ret', 'gap'] + FP) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
                   if f[-18:-8] >= '2026-10-30'], ignore_index=True).drop_duplicates('mint', keep='first')
    X = pd.read_parquet(f'{S}/feats.parquet', columns=['mint', 'recreated'] + FAST); X = X[~X.recreated].drop(columns='recreated')
    TRc = pd.read_parquet(f'{S}/traces.parquet', columns=['mint'] + TRALL)
    for seed in seeds:
        P = scores(src, seed)
        P['q90'] = P.groupby('day').s.transform(lambda x: x.quantile(0.90))
        P = P[P.s >= P.q90].copy()
        P = P.merge(L, on='mint', how='left', validate='1:1').merge(X, on='mint', how='left', validate='1:1').merge(TRc, on='mint', how='left', validate='1:1')
        P['margin'] = P.s - P.cut; P['pick'] = P.s >= P.cut
        P['okres'] = P.ret.notna() & ~P.gap.fillna(False).astype(bool); P['rug'] = (P.ret < -0.4).astype(int)
        for vn, fs in (('rcT', FP + FAST + TRALL + ['s', 'margin']), ('rc0', FP + FAST + ['s', 'margin'])):
            out = f'{S}/rc/{src}_{vn}_s{seed}.parquet'
            if os.path.exists(out): continue
            R, I = [], []
            for d in [d for d in DAYS if d >= FIRST]:
                tr = P[(P.day < d) & P.okres]; te = P[(P.day == d) & P.pick]
                m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(tr[fs], tr.rug), num_boost_round=ROUNDS)
                R.append(pd.DataFrame({'src': src, 'variant': vn, 'seed': seed, 'mint': te.mint.values, 'day': d, 'p': m.predict(te[fs]),
                                       'rug': te.rug.values, 'okres': te.okres.values}))
                g = pd.Series(m.feature_importance('gain'), index=fs)
                I.append(pd.DataFrame({'variant': vn, 'seed': seed, 'day': d, 'feat': fs, 'gain': (g / g.sum()).values}))
            pd.concat(R).to_parquet(out); pd.concat(I).to_parquet(f'{S}/rc/imp_{src}_{vn}_s{seed}.parquet')
            log(f'{src} {vn} seed {seed}: {len(fs)} inputs, last train {len(tr)} rows (rug {tr.rug.mean():.3f})')
    log('done')
