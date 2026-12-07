import pandas as pd, numpy as np
L = pd.read_parquet('legs_quick.parquet'); M = pd.read_parquet('cache/meta.parquet').set_index('mint')
L = L[L.leg == 1].join(M[['s_rsr_sol', 's_buy_sol', 'dev_sol']], on='mint')
L['tp'] = L.ret > 0.25; L['sl'] = (L.ret < -0.15) & (L.ret >= -0.4); L['flat'] = ~L.tp & ~L.sl & ~L.rug
print(L.groupby('var').agg(n=('ret', 'size'), mean_ret=('ret', 'mean'), tp=('tp', 'mean'), sl=('sl', 'mean'), rug=('rug', 'mean'), flat=('flat', 'mean'),
      secs=('secs', 'median'), rsr=('s_rsr_sol', 'median'), others=('s_buy_sol', 'median'), dev=('dev_sol', 'median'), size=('size', 'mean')).round(3).to_string())
print(L.groupby('var').ret.describe(percentiles=[.01, .05, .1, .5, .9]).round(3).to_string())
