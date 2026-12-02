"""Validation of the Dataset reuse in wf.py (+ timing): for one day, a model trained on a FRESH lgb.Dataset with label y2
must equal a model trained on a Dataset first built and trained with label y1, then set_label(y2). Uses the nonsol-live
table (read-only) so it can run before this study's table exists. -> val/dataset_reuse.txt"""
import json, os, sys, time
import numpy as np, pandas as pd, lightgbm as lgb
R = '/root/aiden-bot/research/nonsol-exits'
TAB = sys.argv[1] if len(sys.argv) > 1 else '/root/aiden-bot/research/nonsol-live/table.parquet'
os.makedirs(f'{R}/val', exist_ok=True)
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
QG = ['SOL', 'TTWO', 'SPCX', 'PUMP', 'USDC', 'xStocks', 'memecoin-quote', 'other']
T = pd.read_parquet(TAB, columns=['mint', 'day', 'gap', 'ret', 'nonsol', 'qgroup'] + FP + FAST)
dup = T.mint.duplicated(keep='first'); recre = T.mint.duplicated(keep=False) & ~dup
T = T[~dup].reset_index(drop=True); recre = recre[~dup].reset_index(drop=True)
T = T[(~T.gap.fillna(False).astype(bool) & ~recre & T.ret.notna()).to_numpy()].reset_index(drop=True)
T['is_nonsol'] = T.nonsol.astype(float); T['qgroup_c'] = pd.Categorical(T.qgroup, categories=QG).codes.astype(float)
out = []
for v in ('B', 'C'):
    for nt in (4, 2):
        P = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
                 bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=nt, seed=11)
        fs = FP + FAST + (['is_nonsol', 'qgroup_c'] if v == 'C' else [])
        m = (T.day < '2026-11-15') & (T.nonsol if v == 'B' else True)
        tr = T.loc[m, fs]; y1 = T.ret[m].clip(-1, 1).to_numpy(); rng = np.random.default_rng(0)
        y2 = np.clip(y1 + rng.normal(0, 0.1, len(y1)), -1, 1)   # any other label
        te = T.loc[T.day == '2026-11-16', fs]
        cat = ['qgroup_c'] if v == 'C' else 'auto'
        t = time.time(); ds = lgb.Dataset(tr, y1, categorical_feature=cat, free_raw_data=False)
        lgb.train(P, ds, num_boost_round=300); t1 = time.time() - t
        t = time.time(); ds.set_label(y2); pr = lgb.train(P, ds, num_boost_round=300).predict(te); t2 = time.time() - t
        t = time.time(); pf = lgb.train(P, lgb.Dataset(tr, y2, categorical_feature=cat, free_raw_data=True), num_boost_round=300).predict(te); t3 = time.time() - t
        out.append(f'{v} threads {nt}: rows {len(tr)}; fresh+train {t1:.1f}s, reused train {t2:.1f}s, fresh {t3:.1f}s; '
                   f'reused vs fresh predictions identical: {np.array_equal(pr, pf)} (max diff {np.abs(pr - pf).max():.2e})')
        print(out[-1], flush=True)
open(f'{R}/val/dataset_reuse.txt', 'w').write('\n'.join(out) + '\n')
