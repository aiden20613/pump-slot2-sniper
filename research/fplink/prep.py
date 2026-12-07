"""fplink prep: launch tables 9 Oct .. 6 Dec (pipeline/launches, read only), paper1 prep rules exactly
(first copy of a mint, re-created-later dropped, no gap, ret not NaN). X = fp's 81 inputs (models/meta.json order).
-> cache/X.npy float32? NO: float64 like paper1; cache/meta.parquet; cache/L.parquet (ALL table rows: mint, slot, ts, creator, keep)"""
import glob, json, time
import numpy as np, pandas as pd
S = '/root/aiden-bot/research/fplink/cache'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
LAST_DAY = '2026-12-06'
t0 = time.time()
files = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if f[-18:-8] <= LAST_DAY]
parts, meta = [], []
for f in files:
    d = pd.read_parquet(f, columns=['mint', 'day', 'ts', 'slot', 'creator', 'gap', 'ret', 'secs', 'crash30', 'wx_n'] + FP)
    meta.append(d[['mint', 'day', 'ts', 'slot', 'creator', 'gap', 'ret', 'secs', 'crash30', 'wx_n', 's_rsr_sol', 's_buy_sol', 'dev_sol']]); parts.append(d)
M = pd.concat(meta, ignore_index=True)
dup = M.mint.duplicated(keep='first'); recre = (M.mint.duplicated(keep=False) & ~dup).to_numpy()
ok_all = (~dup).to_numpy() & ~recre & ~M.gap.fillna(False).astype(bool).to_numpy() & M.ret.notna().to_numpy()
L = M[['mint', 'day', 'ts', 'slot', 'creator', 'ret', 'secs', 'gap']].copy(); L['keep'] = ok_all; L['first'] = (~dup).to_numpy()
L.to_parquet(f'{S}/L.parquet')
rows = []; off = 0
for d in parts:
    n = len(d); okp = ok_all[off:off + n]; off += n
    rows.append(d[okp][FP].to_numpy(np.float64))
Xm = np.vstack(rows)
Mk = M[ok_all].reset_index(drop=True).drop(columns='gap')
Mk['lid'] = np.nonzero(ok_all)[0]
np.save(f'{S}/X.npy', Xm); Mk.to_parquet(f'{S}/meta.parquet')
print(f'prep: {Xm.shape}, L {len(L)}, days {Mk.day.min()}..{Mk.day.max()}, {time.time()-t0:.0f}s')
print(Mk.groupby('day').size().tail(8))
