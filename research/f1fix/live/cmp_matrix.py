"""Trainer parity: learner/f1fix_daily.py's training matrix (pipeline-fac/cache) vs research/f1fix cache/X.npy, per column."""
import sys, json, glob, os
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/learner'); import f1fix_daily as F
S = F.CACHE
LF = sorted(f for f in glob.glob('/root/aiden-bot/pipeline/launches/*.parquet') if F.FIRST_DAY <= os.path.basename(f)[:10] <= '2026-12-01')
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
NF = F.build_new(S, LF); Xm, Mk = F.matrix(S, LF, FP, NF)
C = json.load(open('/root/aiden-bot/research/f1fix/cache/cols.json')); fs = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
assert fs == FP + F.FAST + F.NEW + F.F2
M = pd.read_parquet('/root/aiden-bot/research/f1fix/cache/meta.parquet', columns=['mint', 'day'])
n = len(Mk); assert (M.mint.iloc[:n].to_numpy() == Mk.mint.to_numpy()).all()
X = np.load('/root/aiden-bot/research/f1fix/cache/X.npy', mmap_mode='r')
day = Mk.day.to_numpy()
for j, f in enumerate(fs):
    a = Xm[:, j]; r = np.asarray(X[:n, j])
    bad = ~((a == r) | (np.isnan(a) & np.isnan(r)))
    if bad.any():
        d = pd.Series(day[bad]).value_counts().sort_index()
        print(f, int(bad.sum()), 'maxdiff', np.nanmax(np.abs(a[bad] - r[bad])) if np.isfinite(a[bad] - r[bad]).any() else 'nan-only', 'days', dict(list(d.items())[:6]))
print('rows', n, 'done')
