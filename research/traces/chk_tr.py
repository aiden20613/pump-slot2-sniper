"""Compare my rel<=1 trades for one relay hour with the rug study's trades.parquet."""
import sys, pandas as pd
S = '/root/.hermes/cache/scratch/traces'; R = '/root/.hermes/cache/scratch/rugstudy'
tag = sys.argv[1]
M = pd.read_parquet(f'{S}/x/tr_{tag}.parquet'); T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint'])
M = M.merge(T, on='mid')
St = pd.read_parquet(f'{R}/trades.parquet', columns=['mint', 'rel', 'sig', 'ei', 'n_te', 'is_buy', 'sol', 'user', 'outer'])
St = St[(St.rel <= 1) & St.mint.isin(set(M.mint))]
print('mine', len(M), M.mint.nunique(), 'study (same mints)', len(St), St.mint.nunique())
j = St.merge(M, on=['sig', 'ei'], how='outer', suffixes=('_s', '_m'), indicator=True)
print(j._merge.value_counts())
b = j[j._merge == 'both']
for c in ('mint', 'rel', 'n_te', 'is_buy', 'sol', 'user', 'outer'):
    print(c, (b[c + '_s'].astype(str) == b[c + '_m'].astype(str)).mean())
print(j[j._merge != 'both'][['mint_s', 'mint_m', 'rel_s', 'rel_m']].head())
