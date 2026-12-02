"""Retraining-cadence test for plain F1 (fp's 81 inputs + 16 fast rug-memory inputs).

Every K hours at T (aligned to 00:00 UTC): train on launches with ts < T - 24 h (same exclusions / params / rounds as
wf.py), cutoff = 98th pct of the new model's scores on launches in [T - 24 h, T) (out-of-sample, like the bot's
'yesterday's top 2%'), then buy launches in [T, T + K) with score >= cutoff. K = 24 reproduces the nightly rule.
Writes scores_cad/K{K}_s{seed}_{T}.parquet (mint, ts, s, cut). Checkpointed: existing windows are skipped.
    python cadence.py K SEED [SEED ...] [--from YYYY-MM-DD]
"""
import glob, os, sys, time, json
import numpy as np, pandas as pd, lightgbm as lgb
R = '/root/aiden-bot/research/rugmem'; OUT = f'{R}/scores_cad'; os.makedirs(OUT, exist_ok=True)
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('THREADS', 2)))
ROUNDS = 300
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
fs = FP + FAST
a = sys.argv[1:]; start = '2026-10-30'
if '--from' in a:
    i = a.index('--from'); start = a[i + 1]; a = a[:i] + a[i + 2:]
K = int(a[0]); seeds = [int(x) for x in a[1:]]
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'day', 'gap', 'ret'] + FP)
               for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))], ignore_index=True)
dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
L = L[~dup].reset_index(drop=True); recre = recre[~dup].reset_index(drop=True)
X = pd.read_parquet(f'{R}/feats.parquet', columns=['mint', 'recreated'] + FAST)
X = X[~X.recreated].drop(columns='recreated')
L = L.merge(X, on='mint', how='left', validate='1:1')
L['y'] = L.ret.clip(-1, 1)
ok = (~L.gap.fillna(False) & ~recre & L.ret.notna()).to_numpy()
L = L[ok].sort_values('ts').reset_index(drop=True)
ts = L.ts.to_numpy()
T0 = int(pd.Timestamp(start, tz='UTC').timestamp()); T_END = int(ts.max())
wins = list(range(T0, T_END, K * 3600))
log(f'K={K}h seeds {seeds}: {len(wins)} windows from {start}, {len(L)} rows')
for seed in seeds:
    for T in wins:
        out = f'{OUT}/K{K}_s{seed}_{T}.parquet'
        if os.path.exists(out): continue
        tr = L[ts < T - 86400]; cu = L[(ts >= T - 86400) & (ts < T)]; te = L[(ts >= T) & (ts < T + K * 3600)]
        if not len(te) or not len(cu): continue
        m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(tr[fs], tr.y), num_boost_round=ROUNDS)
        cut = float(np.quantile(m.predict(cu[fs]), 0.98))
        pd.DataFrame({'mint': te.mint.values, 'ts': te.ts.values, 's': m.predict(te[fs]), 'cut': cut, 'ret': te.ret.values}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'K={K} seed {seed} {pd.Timestamp(T, unit="s", tz="UTC").tz_convert("America/New_York"):%b %d %H:%M} ET: train {len(tr)}, cut {cut:.5f}, picks {(m.predict(te[fs]) >= cut).sum()}')
        del m
log('done')
