"""Parity: fac2 wf.py F1 vs exits3 STORED (29 Nov) and vs production pipeline-fac F1_s1 (30 Nov, 1 Dec)."""
import pandas as pd, numpy as np, os
S = '/root/aiden-bot/research/fac2/cache/scores'
for s in (1, 2, 3, 4):
    a = pd.read_parquet(f'{S}/F1_s{s}_2026-11-29.parquet').set_index('mint'); b = pd.read_parquet(f'/root/aiden-bot/research/exits3/cache/scores/STORED_s{s}_2026-11-29.parquet').set_index('mint')
    j = a.join(b, rsuffix='_b', how='inner')
    print(f's{s} 29 Nov vs STORED: n {len(j)}/{len(a)}/{len(b)}, max|ds| {np.abs(j.s - j.s_b).max():.2e}, cut {a.cut.iloc[0]:.6f} vs {b.cut.iloc[0]:.6f}, same picks {((j.s >= j.cut) == (j.s_b >= j.cut_b)).mean():.4f}')
for d in ('2026-11-30', '2026-12-01'):
    f = f'{S}/F1_s1_{d}.parquet'
    if not os.path.exists(f): continue
    a = pd.read_parquet(f).set_index('mint'); b = pd.read_parquet(f'/root/aiden-bot/pipeline-fac/cache/scores/F1_s1_{d}.parquet').set_index('mint')
    j = a.join(b, rsuffix='_b', how='inner')
    print(f's1 {d} vs production: n {len(j)}/{len(a)}/{len(b)}, max|ds| {np.abs(j.s - j.s_b).max():.2e}, cut {a.cut.iloc[0]:.6f} vs {b.cut.iloc[0]:.6f}, same picks {((j.s >= j.cut) == (j.s_b >= j.cut_b)).mean():.4f}')
