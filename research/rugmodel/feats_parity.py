import pandas as pd, numpy as np
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
a = pd.read_parquet('/root/.hermes/cache/scratch/rugmodel/feats.parquet', columns=['mint', 'recreated', 'k_nm'] + FAST)
b = pd.read_parquet('/root/aiden-bot/research/rugwave/feats.parquet', columns=['mint', 'recreated', 'k_nm'] + FAST)
a = a[~a.recreated]; b = b[~b.recreated]
m = a.merge(b, on='mint', suffixes=('_a', '_b'))
print('rows new', len(a), 'old', len(b), 'shared', len(m))
for c in FAST + ['k_nm']:
    x, y = m[c + '_a'], m[c + '_b']
    eq = (x == y) | (x.isna() & y.isna()) if c == 'k_nm' else np.isclose(x, y, equal_nan=True)
    print(c, f'{np.mean(eq)*100:.4f}%')
