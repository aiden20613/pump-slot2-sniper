"""Parity: exits3 cache/feats.parquet (built to 29 Nov) vs rugwave/feats.parquet (to 25 Nov) on FAST inputs."""
import numpy as np, pandas as pd
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
A = pd.read_parquet('/root/aiden-bot/research/rugwave/feats.parquet', columns=['mint', 'recreated', 'day'] + FAST)
B = pd.read_parquet('/root/aiden-bot/research/exits3/cache/feats.parquet', columns=['mint', 'recreated', 'day'] + FAST)
A = A[~A.recreated]; B = B[~B.recreated]
print('rows A', len(A), A.day.max(), 'B', len(B), B.day.max())
M = A.merge(B, on='mint', suffixes=('_a', '_b'))
print('merged', len(M))
for c in FAST:
    eq = np.isclose(M[c + '_a'].to_numpy(float), M[c + '_b'].to_numpy(float), equal_nan=True, atol=1e-9)
    print(f'{c:14s} equal {eq.mean()*100:.4f}%')
print('B rows per day 26-29 Nov', B[B.day >= '2026-11-26'].day.value_counts().sort_index().to_dict())
