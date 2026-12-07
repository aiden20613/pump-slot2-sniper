"""f1fix HOURLY retraining (V2 = V0 inputs, V3 = V1 inputs, V5t/V5w = V1 inputs + downside target), H0 (env) .. 2 Dec 13:00 UTC.
Model for hour [T, T+1h): trained on every row whose outcome finished before T (ts + 150 <= T; all history from 9 Oct),
weight w = 1 + 10 * 0.5 ** ((T - ts) / 24 h)  (all history kept, the last day ~7-11x, half-life 24 h), daily.py PARAMS, 300 rounds.
Cutoff at T = q98 of the OUT-OF-SAMPLE scores the hourly models gave the launches of [T - 24 h, T) (each launch scored by the
model active at its own hour) = 'yesterday's q98' made rolling. the first 24 h are warm-up for that cutoff (not evaluated).
NO LOOK-AHEAD: training rows and cutoff use only outcomes / scores available before T.
    python hourly.py VAR SEED       -> cache/hr/<VAR>_s<seed>.parquet (mint, ts, hour, s) + per-hour train seconds in the log
"""
import os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/f1fix')
from wf import S, ALL, VAR, PARAMS, target
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)
HV = {'V2': 'V0', 'V3': 'V1', 'V5tH': 'V5t', 'V5wH': 'V5w', 'V4tH': 'V4t'}
var = sys.argv[1]; k = int(sys.argv[2])
fs, mode = VAR[HV[var]]
cols = np.array([ALL.index(c) for c in fs])
Xm = np.load(f'{S}/X.npy', mmap_mode='r')
Mk = pd.read_parquet(f'{S}/meta.parquet', columns=['mint', 'ts', 'ret'])
ts = Mk.ts.to_numpy(np.float64); y, wr = target(Mk.ret.to_numpy(np.float64), mode)
H0 = int(os.environ["H0"])  # first model hour (unix UTC)
H1 = int(os.environ.get('H1', 1796216400))  # 2026-12-02 13:00 UTC
os.makedirs(f'{S}/hr', exist_ok=True)
out = f'{S}/hr/{var}_s{k}.parquet'
done = pd.read_parquet(out) if os.path.exists(out) else None
parts = [done] if done is not None else []
start = int(done.hour.max()) + 3600 if done is not None else H0
def mat(ix):
    A = np.asarray(Xm[ix]); return A if len(cols) == Xm.shape[1] else np.ascontiguousarray(A[:, cols])
for T in range(start, H1, 3600):
    t1 = time.time()
    itr = np.nonzero(ts + 150 <= T)[0]
    w = 1.0 + 10.0 * 0.5 ** ((T - ts[itr]) / 86400.0)
    if wr is not None: w = w * wr[itr]
    m = lgb.train({**PARAMS, 'seed': k}, lgb.Dataset(mat(itr), y[itr], weight=w, feature_name=fs, free_raw_data=True), num_boost_round=300)
    ite = np.nonzero((ts >= T) & (ts < T + 3600))[0]
    s = m.predict(mat(ite)) if len(ite) else np.zeros(0)
    parts.append(pd.DataFrame({'mint': Mk.mint.to_numpy()[ite], 'ts': ts[ite], 'hour': T, 's': s}))
    del m
    if (T - H0) % (6 * 3600) == 0 or T + 3600 >= H1:
        P = pd.concat(parts, ignore_index=True); P.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    log(f'{var} {k} {pd.Timestamp(T, unit="s")}: train {len(itr)} rows {time.time()-t1:.0f}s, scored {len(ite)}')
P = pd.concat(parts, ignore_index=True); P.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
log('done')
