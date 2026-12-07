"""F1 matrix for link_f1fac: COPY of scratch/link_all/V (V1F 146-input matrix, rows 9 Oct..6 Dec; first 97 cols = F1 = fp 81 + FAST 16,
same order as rugwave/wf.py) -> scratch/link_f1fac/F/XF.npy (97 cols), MF.parquet, LKF.npy (19 lk_* cols, fplink link_best, hub 30)."""
import json, shutil, numpy as np
V = '/root/.hermes/cache/scratch/link_all/V'; O = '/root/.hermes/cache/scratch/link_f1fac/F'
c = json.load(open(f'{V}/cols.json'))
X = np.load(f'{V}/XV.npy', mmap_mode='r')
XF = np.empty((X.shape[0], 97))
for a in range(0, X.shape[0], 200000): XF[a:a+200000] = X[a:a+200000, :97]
np.save(f'{O}/XF.npy', XF); json.dump(c[:97], open(f'{O}/cols.json', 'w'))
for f in ('LKV.npy', 'MV.parquet', 'lk_cols.json'): shutil.copy(f'{V}/{f}', f'{O}/{f}')
print(XF.shape)
