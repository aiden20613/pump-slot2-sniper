"""Shared float64 matrix for the walk-forwards of this study (F1 parity check, fp = rugwave 'base', ens).
Same rows as research/rugwave/wf.py and exits3/wf3.py: launch tables 9 Oct .. 29 Nov (fixed), first copy of a mint, launches
re-created later dropped, no gap, ret not NaN. Columns = fp's 81 inputs + 16 FAST rug-memory inputs (exits3/cache/feats.parquet,
proven 100% equal to rugwave feats to 25 Nov and extended to 29 Nov).
-> cache/X.npy (rows x 97 float64), cache/meta.parquet (mint, day, ts, ret, secs, busy, s_rsr_sol, s_buy_sol, dev_sol)
"""
import glob, json, time
import numpy as np, pandas as pd
S = '/root/aiden-bot/research/fastrug/cache'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
LAST_DAY = '2026-12-02'
t0 = time.time()
files = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if f[-18:-8] <= '2026-12-01'] + [f for f in sorted(glob.glob('/root/aiden-bot/research/fastrug/pl/launches/*.parquet')) if f[-18:-8] <= LAST_DAY]
X = pd.read_parquet('/root/aiden-bot/research/fastrug/cache/feats.parquet', columns=['mint', 'recreated'] + FAST)
X = X[~X.recreated].drop(columns='recreated').set_index('mint')
parts, meta = [], []
for f in files:
    d = pd.read_parquet(f, columns=['mint', 'day', 'ts', 'gap', 'ret', 'secs'] + FP)
    meta.append(d[['mint', 'day', 'ts', 'gap', 'ret', 'secs', 's_rsr_sol', 's_buy_sol', 'dev_sol']]); parts.append(d)
M = pd.concat(meta, ignore_index=True)
dup = M.mint.duplicated(keep='first'); recre = (M.mint.duplicated(keep=False) & ~dup).to_numpy()
ok_all = (~dup).to_numpy() & ~recre & ~M.gap.fillna(False).astype(bool).to_numpy() & M.ret.notna().to_numpy()
rows = []; off = 0
for d in parts:
    n = len(d); okp = ok_all[off:off + n]; off += n
    d = d[okp]
    A = pd.concat([d[FP].reset_index(drop=True), X.reindex(d.mint).reset_index(drop=True)], axis=1)
    assert A[FAST[0]].notna().all()
    rows.append(A[FP + FAST].to_numpy(np.float64))
Xm = np.vstack(rows)
Mk = M[ok_all].reset_index(drop=True).drop(columns='gap')
Mk['busy'] = (Mk.s_buy_sol + Mk.dev_sol) >= 0.5
np.save(f'{S}/X.npy', Xm); Mk.to_parquet(f'{S}/meta.parquet')
print(f'prep: {Xm.shape}, days {Mk.day.min()}..{Mk.day.max()}, busy {Mk.busy.mean():.3f}, {time.time()-t0:.0f}s')
