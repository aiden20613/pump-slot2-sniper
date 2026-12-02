import pandas as pd
S = '/root/.hermes/cache/scratch/groups'
C = pd.read_parquet(f'{S}/coins.parquet'); W = pd.read_parquet(f'{S}/coin_wallets.parquet').merge(C[['mint', 'cls', 'net_sol']], on='mint')
W['r'] = W.role.str.split(':').str[0]
for r in ['creator', 'early', 'seller']:
    x = W[W.r == r].groupby('wallet').agg(rug=('cls', lambda s: (s == 'rug').sum()), win=('cls', lambda s: (s == 'win').sum()), n=('mint', 'nunique'))
    print(r, 'wallets', len(x), 'in>=2 rugs', (x.rug >= 2).sum(), 'in>=2 rugs & 0 win', ((x.rug >= 2) & (x.win == 0)).sum())
    print(x.sort_values('rug', ascending=False).head(8).to_string())
