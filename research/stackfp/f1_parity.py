"""Parity: this study's wf.py F1 scores vs the stored walk-forward (rugwave/scores to 25 Nov, exits3 STORED after)."""
import glob, numpy as np, pandas as pd
S = '/root/aiden-bot/research/stackfp/cache/scores'
for f in sorted(glob.glob(f'{S}/F1_s*_*.parquet')):
    n = f.split('/')[-1]; seed = n.split('_')[1]; d = n[-18:-8]
    ref = (f'/root/aiden-bot/research/rugwave/scores/F1_{seed}_{d}.parquet' if d <= '2026-11-25'
           else f'/root/aiden-bot/research/exits3/cache/scores/STORED_{seed}_{d}.parquet')
    a = pd.read_parquet(f).set_index('mint'); b = pd.read_parquet(ref).set_index('mint').reindex(a.index)
    print(n, 'rows', len(a), 'max |ds|', float(np.abs(a.s - b.s).max()), 'cut eq', a.cut.iloc[0] == b.cut.iloc[0], 'exact', bool((a.s == b.s).all()))
