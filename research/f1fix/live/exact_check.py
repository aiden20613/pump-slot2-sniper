"""Proof that the trainer's training code = research wf.py: train on the RESEARCH matrix (days < 2026-11-30) with
learner/f1fix_daily.py PARAMS / seed / rounds and compare 1 Dec scores with research V1F_s1_2026-12-01 (must be exact)."""
import json, sys
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/learner'); import f1fix_daily as F
R = '/root/aiden-bot/research/f1fix/cache'
C = json.load(open(f'{R}/cols.json')); fs = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
M = pd.read_parquet(f'{R}/meta.parquet', columns=['mint', 'day', 'ret']); X = np.load(f'{R}/X.npy', mmap_mode='r')
day = M.day.to_numpy(); y = np.clip(M.ret.to_numpy(np.float64), -1, 1)
itr = np.nonzero(day < '2026-11-30')[0]; icu = np.nonzero(day == '2026-11-30')[0]; ite = np.nonzero(day == '2026-12-01')[0]
m = lgb.train({**F.PARAMS, 'seed': F.SEED}, lgb.Dataset(np.asarray(X[itr]), y[itr], feature_name=fs, free_raw_data=True), num_boost_round=F.ROUNDS)
cut = float(np.quantile(m.predict(np.asarray(X[icu])), 0.98)); s = m.predict(np.asarray(X[ite]))
B = pd.read_parquet(f'{R}/scores/V1F_s1_2026-12-01.parquet')
print(f'trainer code on the research matrix: max|ds| {np.abs(s - B.s.to_numpy()).max():.3e}, cut {cut:.8f} vs {B.cut.iloc[0]:.8f}')
