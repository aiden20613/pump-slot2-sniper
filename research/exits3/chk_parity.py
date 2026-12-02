"""Parity: wf3 STORED scores vs rugwave F1 scores (same seed, day)."""
import glob, os, numpy as np, pandas as pd
for f in sorted(glob.glob('/root/aiden-bot/research/exits3/cache/scores/STORED_s*_2026-11-25.parquet')):
    b = os.path.basename(f).replace('STORED', 'F1')
    A = pd.read_parquet(f'/root/aiden-bot/research/rugwave/scores/{b}'); B = pd.read_parquet(f)
    M = A.merge(B, on='mint', suffixes=('_a', '_b'))
    print(b, 'rows', len(A), len(B), len(M), 'max |ds|', float(np.abs(M.s_a - M.s_b).max()), 'cut', A.cut.iloc[0], B.cut.iloc[0],
          'picks equal', ((M.s_a >= M.cut_a) == (M.s_b >= M.cut_b)).mean())
