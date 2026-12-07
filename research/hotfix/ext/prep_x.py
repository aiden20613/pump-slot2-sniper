"""Shared float64 matrix for f1fix (copy of research/fastrug/prep_x.py + new columns).
Rows = launch tables 9 Oct .. 1 Dec (pipeline/launches, read-only) + 2 Dec 00-12h (f1fix/pl replay), first copy of a mint,
re-created mints dropped, no gap, ret not NaN; 2 Dec launches later than 12:57:30 UTC dropped (their 150 s outcome window
runs past the replayed hours). Columns: fp 81 + FAST 16 (= F1, cache/feats.parquet) + NEW 18 (build_new.py) + F2 32 (feats2).
-> cache/X.npy, cache/meta.parquet, cache/cols.json
"""
import glob, json, time
import numpy as np, pandas as pd
S = '/root/aiden-bot/research/hotfix/ext/cache'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
NEW = ['nb_dev_share', 'nb_dev_rnd', 'nb_dev_rndraw', 'nb_top_share', 'nb_hhi', 'nb_top_nc_sol', 'nb_top_nc_share', 'nb_nc_ge1',
       'nb_big1', 'nb_rnd_nc', 'nb_n_w', 'dv_n60', 'dv_n6h', 'dv_rug6h', 'dv_rugsh6h', 'dv_since_rug', 'tb_n6h', 'tb_rugsh6h']
END = 1796232600 - 150  # 2 Dec 17:30 UTC
t0 = time.time()
files = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if f[-18:-8] <= '2026-12-01'] + \
        sorted(glob.glob('/root/aiden-bot/research/hotfix/ext/pl/launches/*.parquet'))
X = pd.read_parquet(f'{S}/feats.parquet', columns=['mint', 'recreated'] + FAST)
X = X[~X.recreated].drop(columns='recreated').set_index('mint')
N = pd.read_parquet(f'{S}/newfeats.parquet').drop(columns=['mid', 'day']).set_index('mint')
F2df = pd.read_parquet(f'{S}/feats2.parquet').drop(columns=['mid']).drop_duplicates('mint').set_index('mint')
F2 = list(F2df.columns)
parts, meta = [], []
for f in files:
    d = pd.read_parquet(f, columns=['mint', 'day', 'ts', 'gap', 'ret', 'secs'] + FP)
    meta.append(d[['mint', 'day', 'ts', 'gap', 'ret', 'secs', 's_rsr_sol', 's_buy_sol', 'dev_sol']]); parts.append(d)
M = pd.concat(meta, ignore_index=True)
dup = M.mint.duplicated(keep='first'); recre = (M.mint.duplicated(keep=False) & ~dup).to_numpy()
ok_all = (~dup).to_numpy() & ~recre & ~M.gap.fillna(False).astype(bool).to_numpy() & M.ret.notna().to_numpy() & (M.ts.to_numpy() <= END)
rows = []; off = 0
for d in parts:
    n = len(d); okp = ok_all[off:off + n]; off += n
    d = d[okp]
    A = pd.concat([d[FP].reset_index(drop=True), X.reindex(d.mint).reset_index(drop=True),
                   N.reindex(d.mint).reset_index(drop=True), F2df.reindex(d.mint).reset_index(drop=True)], axis=1)
    assert A[FAST[0]].notna().all() and A['nb_dev_rnd'].notna().all()
    rows.append(A[FP + FAST + NEW + F2].to_numpy(np.float64))
Xm = np.vstack(rows)
Mk = M[ok_all].reset_index(drop=True).drop(columns='gap')
np.save(f'{S}/X.npy', Xm); Mk.to_parquet(f'{S}/meta.parquet')
json.dump(dict(FP=FP, FAST=FAST, NEW=NEW, F2=F2), open(f'{S}/cols.json', 'w'))
print(f'prep: {Xm.shape}, days {Mk.day.min()}..{Mk.day.max()}, F2 missing share {np.isnan(Xm[:, -len(F2):]).all(1).mean():.4f}, {time.time()-t0:.0f}s')
# rows identical to fastrug's matrix on the shared part?
o = pd.read_parquet('/root/aiden-bot/research/fastrug/cache/meta.parquet', columns=['mint'])
k = min(len(o), len(Mk)); same = (o.mint.iloc[:k].to_numpy() == Mk.mint.iloc[:k].to_numpy()).mean()
Xo = np.load('/root/aiden-bot/research/fastrug/cache/X.npy', mmap_mode='r')
nd = int((Mk.day < '2026-12-02').sum())
eq = np.array_equal(np.asarray(Xo[:nd]), Xm[:nd, :97], equal_nan=True)
print(f'vs fastrug matrix: row order same {same:.6f} over {k}; fp+FAST values identical on days <= 1 Dec: {eq}')
