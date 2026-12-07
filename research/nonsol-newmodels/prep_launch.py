"""launches/<day>.parquet (SOL + non-SOL, nonsol-exits table order) + cache/targets.parquet + cache/feats.parquet (FAST, names)."""
import os, numpy as np, pandas as pd
NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'
T = pd.read_parquet('/root/aiden-bot/research/nonsol-exits/table.parquet')
for d, g in T.groupby('day', sort=True):
    g.to_parquet(f'{NM}/launches/{d}.parquet', index=False)
L = T.drop_duplicates('mint', keep='first').reset_index(drop=True)
L['mid'] = np.arange(len(L), dtype=np.int32)
L['vq0'] = np.where(L.nonsol, L.init_vqr, 0).astype(np.float64)
L['rug'] = L.ret < -0.4
L[['mid', 'mint', 'slot', 'ts', 'day', 'vq0', 'rug', 'nonsol']].to_parquet(f'{C}/targets.parquet', index=False)
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
T[['mint', 'recreated', 'k_nm', 'k_sy'] + FAST].to_parquet(f'{C}/feats.parquet', index=False)
print('targets', len(L), 'nonsol', int(L.nonsol.sum()), 'rugs', int(L.rug.sum()), 'vq0 missing on nonsol', int((L.nonsol & ~(L.vq0 > 0)).sum()))
