import pandas as pd
D = pd.read_parquet('val/all_tab/2026-11-22.parquet')
N = D[D.quote_mint.notna()]
g = N.groupby('quote_mint').agg(n=('mint', 'size'), vq0_med=('init_vqr', 'median'), vq0_min=('init_vqr', 'min'), vq0_max=('init_vqr', 'max'), ret=('ret', 'mean'), crash=('crash', 'mean'))
print(g.sort_values('n', ascending=False).head(15).to_string())
print(N.ret.describe())
