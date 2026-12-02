import pandas as pd
O = '/root/.hermes/cache/scratch/slow'
L = pd.read_parquet(f'{O}/launches.parquet')
R = pd.read_parquet(f'{O}/agg.parquet')
D = L.merge(R, on='mid')
z = D[D.n_tr.isna()]
print('no-trade launches', len(z), 'dev_sol>0', (z.dev_sol > 0).mean(), 's_trades>0', (z.s_trades > 0).mean(), 'n_trades>0', (z.n_trades > 0).mean())
print(z.groupby('day').size())
print(z[['mint', 'ts', 'dev_sol', 's_trades', 'n_trades', 'ret', 'why']].head())
print('ret mean of no-trade', z.ret.mean(), z.why.value_counts().head())
