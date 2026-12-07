"""cache/X.npy = f1fix/cache/X.npy rows for days < 2 Dec (exactly what the f1fix/hotfix V1F baseline trained on) + hotfix/ext rows
for 2 Dec (to 17:30 UTC, = hotfix scores2). ext differs from f1fix on ~155 old rows in 2 factory-history columns (recomputed labels)."""
import numpy as np, pandas as pd
a = np.load('/root/aiden-bot/research/f1fix/cache/X.npy', mmap_mode='r'); b = np.load('/root/aiden-bot/research/hotfix/ext/cache/X.npy', mmap_mode='r')
mb = pd.read_parquet('/root/aiden-bot/research/hotfix/ext/cache/meta.parquet', columns=['day'])
n = int((mb.day < '2026-12-02').sum())
X = np.lib.format.open_memmap('/root/aiden-bot/research/skidea/cache/X.npy', mode='w+', dtype=a.dtype, shape=b.shape)
for s in range(0, n, 100000): X[s:min(n, s + 100000)] = a[s:min(n, s + 100000)]
X[n:] = b[n:]; X.flush(); print('wrote', X.shape, 'old rows', n)
