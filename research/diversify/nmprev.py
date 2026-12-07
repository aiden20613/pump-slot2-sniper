"""nm_prev (how many earlier launches had this name; 0 = first-time name) per mint, from the ext cache matrix (fp input)."""
import json, numpy as np, pandas as pd
EXT = '/root/aiden-bot/research/hotfix/ext/cache'
C = json.load(open(f'{EXT}/cols.json')); ALL = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
X = np.load(f'{EXT}/X.npy', mmap_mode='r'); j = ALL.index('nm_prev')
M = pd.read_parquet(f'{EXT}/meta.parquet', columns=['mint', 'day'])
v = np.empty(len(M))
for i in range(0, len(M), 100000): v[i:i + 100000] = X[i:i + 100000, j]
D = pd.DataFrame({'mint': M.mint, 'day': M.day, 'nm_prev': v}).drop_duplicates('mint')
D.to_parquet('/root/aiden-bot/research/diversify/cache/nm_prev.parquet')
print(len(D), 'nan', np.isnan(v).mean(), 'first-time share', (np.nan_to_num(v) == 0).mean())
print(D[D.day >= '2026-10-30'].groupby('day').nm_prev.apply(lambda s: (s.fillna(0) == 0).mean()).round(3).to_string())
