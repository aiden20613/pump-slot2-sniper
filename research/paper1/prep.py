"""paper1 shared matrix: launch tables 9 Oct .. 2 Dec (pipeline/launches, read only), same rows as stackfp/prep.py
(first copy of a mint, re-created-later dropped, no gap, ret not NaN). Columns = fp's 81 inputs (paper FEATURES order:
base = [:27], template = [:36], shape = [:49], copy = [:60], fp = all 81).
-> cache/X.npy float64, cache/meta.parquet (mint, day, ts, ret, secs, busy, crash30, wx_n, s_rsr_sol)"""
import glob, json, time
import numpy as np, pandas as pd
S = '/root/aiden-bot/research/paper1/cache'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
LAST_DAY = '2026-12-02'
t0 = time.time()
files = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if f[-18:-8] <= LAST_DAY]
parts, meta = [], []
for f in files:
    d = pd.read_parquet(f, columns=['mint', 'day', 'ts', 'gap', 'ret', 'secs', 'crash30', 'wx_n'] + FP)
    meta.append(d[['mint', 'day', 'ts', 'gap', 'ret', 'secs', 'crash30', 'wx_n', 's_rsr_sol', 's_buy_sol', 'dev_sol']]); parts.append(d)
M = pd.concat(meta, ignore_index=True)
dup = M.mint.duplicated(keep='first'); recre = (M.mint.duplicated(keep=False) & ~dup).to_numpy()
ok_all = (~dup).to_numpy() & ~recre & ~M.gap.fillna(False).astype(bool).to_numpy() & M.ret.notna().to_numpy()
rows = []; off = 0
for d in parts:
    n = len(d); okp = ok_all[off:off + n]; off += n
    rows.append(d[okp][FP].to_numpy(np.float64))
Xm = np.vstack(rows)
Mk = M[ok_all].reset_index(drop=True).drop(columns='gap')
Mk['busy'] = (Mk.s_buy_sol + Mk.dev_sol) >= 0.5
np.save(f'{S}/X.npy', Xm); Mk.to_parquet(f'{S}/meta.parquet')
print(f'prep: {Xm.shape}, days {Mk.day.min()}..{Mk.day.max()}, busy {Mk.busy.mean():.3f}, {time.time()-t0:.0f}s')
print(Mk.groupby('day').size().tail(6))
print('crash30 nan', Mk.crash30.isna().mean(), 'wx_n<20', (Mk.wx_n < 20).mean())
