"""BUYSEQ training sample: per launch the k=1 row + up to NS (=5) random other k rows (rng seed 0, same for all model seeds).
-> cache/train_sample.parquet (mid, day, FEATS, LAB)"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/buyseq'); from bs import *
NS = 5; rng = np.random.default_rng(0)
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'day']).set_index('mid').day
out = []
for d in DAYS_ALL:
    f = f'{S}/days/{d}.parquet'
    if not os.path.exists(f): print('missing', d); continue
    R = pd.read_parquet(f)
    r = rng.random(len(R)); R['_r'] = np.where(R.k == 1, -1.0, r)
    R = R.sort_values(['mid', '_r']); R['_n'] = R.groupby('mid').cumcount()
    R = R[R._n <= NS].drop(columns=['_r', '_n']); R.insert(1, 'day', d)
    out.append(R); print(d, len(R), flush=True)
A = pd.concat(out, ignore_index=True); A.to_parquet(f'{S}/train_sample.parquet'); print('sample rows', len(A))
