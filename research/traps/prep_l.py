"""Build the V1F 146-input matrix for ALL launch-table days (to the factory cache's last day) with the LIVE learner's own
code (learner/f1fix_daily.py build_new + matrix, read-only cache pipeline-fac/cache), so 2-3 Dec are covered too.
-> cache/XL.npy (float64, rows x 146), cache/ML.parquet (mint, day, ts, ret, secs, s_rsr_sol); checks rows/values vs
research/f1fix/cache/X.npy on shared mints."""
import sys, glob, os, json
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/learner')
import f1fix_daily as L
ROOT = '/root/aiden-bot'; S = L.CACHE; O = '/root/aiden-bot/research/traps/cache'
T = pd.read_parquet(f'{S}/targets.parquet', columns=['day']); cache_last = str(T.day.max()); del T
LF = sorted(f for f in glob.glob(f'{ROOT}/pipeline/launches/*.parquet') if L.FIRST_DAY <= os.path.basename(f)[:10] <= cache_last)
FP = json.load(open(f'{ROOT}/models/meta.json'))['models']['fp']['features']
NF = L.build_new(S, LF)
Xm, Mk = L.matrix(S, LF, FP, NF); del NF
fs = FP + L.FAST + L.NEW + L.F2
ex = pd.concat([pd.read_parquet(f, columns=['mint', 'secs', 's_rsr_sol']) for f in LF]).drop_duplicates('mint')
Mk = Mk.merge(ex, on='mint', how='left')
np.save(f'{O}/XL.npy', Xm); Mk.to_parquet(f'{O}/ML.parquet'); json.dump(fs, open(f'{O}/cols_l.json', 'w'))
L.log(f'XL {Xm.shape} days {Mk.day.min()}..{Mk.day.max()}')
# parity vs research f1fix X.npy
C = json.load(open(f'{ROOT}/research/f1fix/cache/cols.json')); ALL = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
V1F = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
X0 = np.load(f'{ROOT}/research/f1fix/cache/X.npy', mmap_mode='r'); M0 = pd.read_parquet(f'{ROOT}/research/f1fix/cache/meta.parquet', columns=['mint', 'day'])
i0 = pd.Series(np.arange(len(M0)), index=M0.mint); i1 = pd.Series(np.arange(len(Mk)), index=Mk.mint)
sh = i0.index.intersection(i1.index)
print('rows research', len(M0), 'learner', len(Mk), 'shared', len(sh), 'research-only', len(i0.index.difference(i1.index)))
rng = np.random.default_rng(0); s = rng.choice(len(sh), min(50000, len(sh)), replace=False); sm = sh[s]
A = np.asarray(X0[np.sort(i0[sm].to_numpy())]); o0 = np.argsort(np.argsort(i0[sm].to_numpy()))
A = A[o0][:, [ALL.index(c) for c in fs]]; B = Xm[i1[sm].to_numpy()]
eq = ((A == B) | (np.isnan(A) & np.isnan(B)))
bad = pd.Series(1 - eq.mean(0), index=fs); print('cols with any diff:', (bad > 0).sum()); print(bad[bad > 0].sort_values().tail(20).to_string())
print('rows all-equal', eq.all(1).mean())
