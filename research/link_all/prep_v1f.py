"""link_all V1F matrix: 146 V1F inputs for 9 Oct .. 6 Dec.
Rows <= 3 Dec = research/traps/cache/XL.npy + ML.parquet (the matrix facgate/rwfix BASE ran on -> stored BASE reproduces).
Rows 4-6 Dec = learner/f1fix_daily.py build_new()+matrix() (imported read-only) on a COPY of the nightly factory cache
(scratch/link_all/fac = pipeline-fac/cache copied 7 Dec 03:20 UTC; covers to 6 Dec) = exactly what live's learner builds.
Also checks the nightly-built rows vs XL.npy on <= 3 Dec (parity report).
Link inputs: research/fplink/cache/link_best.parquet (hub 30) mapped by mint via fplink L.parquet lid.
-> scratch/link_all/V/XV.npy (float64), MV.parquet (mint, day, ts, ret, secs), LKV.npy (19 link cols, same rows), lk_cols.json"""
import json, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/learner')
import f1fix_daily as F
T = '/root/aiden-bot/research/traps/cache'; FL = '/root/aiden-bot/research/fplink/cache'
SC = '/root/.hermes/cache/scratch/link_all'; S = f'{SC}/fac'; O = f'{SC}/V'
import os, glob; os.makedirs(O, exist_ok=True)
t0 = time.time()
fs = json.load(open(f'{T}/cols_l.json'))
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert fs == FP + F.FAST + F.NEW + F.F2
LFILES = sorted(f for f in glob.glob('/root/aiden-bot/pipeline/launches/*.parquet') if '2026-10-09' <= os.path.basename(f)[:10] <= '2026-12-06')
NF = F.build_new(S, LFILES)
Xn, Mn = F.matrix(S, LFILES, FP, NF); del NF
print(f'nightly matrix {Xn.shape} {time.time()-t0:.0f}s', flush=True)
XL = np.load(f'{T}/XL.npy', mmap_mode='r'); ML = pd.read_parquet(f'{T}/ML.parquet')
# parity on <= 3 Dec
pos = pd.Series(np.arange(len(Mn)), index=Mn.mint)
j = pos.reindex(ML.mint).to_numpy()
print('XL rows found in nightly matrix:', np.isfinite(j).mean())
jj = j[np.isfinite(j)].astype(int); ii = np.nonzero(np.isfinite(j))[0]
diffcols = {}
for a in range(0, len(ii), 200000):
    A = np.asarray(XL[ii[a:a + 200000]]); B = Xn[jj[a:a + 200000]]
    ne = ~((A == B) | (np.isnan(A) & np.isnan(B)))
    for c in np.nonzero(ne.any(0))[0]: diffcols[fs[c]] = diffcols.get(fs[c], 0) + int(ne[:, c].sum())
    if a == 0: rowsdiff = 0
    rowsdiff += int(ne.any(1).sum())
print('rows differing:', rowsdiff, 'of', len(ii), 'cols:', diffcols)
new = (Mn.day >= '2026-12-04').to_numpy()
XV = np.vstack([np.asarray(XL), Xn[new]])
MV = pd.concat([ML[['mint', 'day', 'ts', 'ret', 'secs']], Mn[new][['mint', 'day', 'ts', 'ret']].assign(secs=np.nan)], ignore_index=True)
# secs for new rows from the launch tables
sec = pd.concat([pd.read_parquet(f, columns=['mint', 'secs']) for f in LFILES[-4:]]).drop_duplicates('mint').set_index('mint').secs
MV.loc[len(ML):, 'secs'] = MV.mint.iloc[len(ML):].map(sec).to_numpy()
assert MV.mint.is_unique
L = pd.read_parquet(f'{FL}/L.parquet', columns=['mint', 'first'])
LK = pd.read_parquet(f'{FL}/link_best.parquet').set_index('lid')
LKC = [c for c in LK.columns if c.startswith('lk_')]
lid = pd.Series(np.nonzero(L['first'].to_numpy())[0], index=L.mint[L['first']].to_numpy())
li = lid.reindex(MV.mint).to_numpy()
print('V1F rows with a link row:', np.isfinite(li).mean())
LKV = LK.reindex(li)[LKC].to_numpy(np.float64)
np.save(f'{O}/XV.npy', XV); np.save(f'{O}/LKV.npy', LKV); MV.to_parquet(f'{O}/MV.parquet')
json.dump(LKC, open(f'{O}/lk_cols.json', 'w')); json.dump(fs, open(f'{O}/cols.json', 'w'))
print(f'XV {XV.shape}, days {MV.day.min()}..{MV.day.max()}', MV.groupby('day').size().tail(5).to_dict(), f'{time.time()-t0:.0f}s')
