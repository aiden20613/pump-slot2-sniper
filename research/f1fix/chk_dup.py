import json, numpy as np, pandas as pd
C = json.load(open('cache/cols.json')); ALL = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
X = np.load('cache/X.npy', mmap_mode='r'); ix = np.arange(0, X.shape[0], 20)
A = pd.DataFrame(np.asarray(X[ix]), columns=ALL)
old = C['FP'] + C['FAST']
for c in C['NEW']:
    r = A[old].corrwith(A[c], method='spearman').abs().sort_values(ascending=False)
    print(f'{c:16s} nonnull {A[c].notna().mean():.2f}  closest old input {r.index[0]} rho {r.iloc[0]:.2f}')
