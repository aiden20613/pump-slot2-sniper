"""Parity: modelsveto rm_feats_all / cands / preds vs rugmodel originals (on F1 candidates and picks)."""
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/rugmodel'; O = '/root/.hermes/cache/scratch/modelsveto'
a = pd.read_parquet(f'{S}/cands.parquet'); b = pd.read_parquet(f'{O}/cands.parquet')
print('cands equal', a.reset_index(drop=True).equals(b.reset_index(drop=True)), len(a), len(b))
r0 = pd.read_parquet(f'{S}/rm_feats.parquet'); r1 = pd.read_parquet(f'{O}/rm_feats_all.parquet')
m = r0.merge(r1, on='mint', suffixes=('', '_n'))
print('rm rows', len(r0), 'matched', len(m))
bad = []
for c in r0.columns:
    if c == 'mint': continue
    x, y = m[c].to_numpy(float), m[c + '_n'].to_numpy(float)
    eq = (np.isclose(x, y, equal_nan=True)).mean()
    if eq < 1: bad.append((c, eq))
print('features not 100% equal:', bad)
for s in (1, 2, 3, 4):
    p0 = pd.read_parquet(f'{S}/preds/full_s{s}.parquet'); p1 = pd.read_parquet(f'{O}/preds/full_s{s}.parquet')
    q = p0.merge(p1, on=['mint', 'day'], suffixes=('', '_n'))
    print(f'seed {s}: orig rows {len(p0)} matched {len(q)}; max |dp| {np.abs(q.p - q.p_n).max():.2e}; '
          f'picks max |dp| {np.abs(q.p - q.p_n)[q.pick].max():.2e}; veto0.3 agree {((q.p >= .3) == (q.p_n >= .3)).mean():.5f}')
    print(f'   all-launch preds {len(p1)}, f1cand share {p1.f1cand.mean():.3f}, P>=0.3 share all {(p1.p >= .3).mean():.3f}, '
          f'non-cand {(p1.p[~p1.f1cand] >= .3).mean():.3f}')
