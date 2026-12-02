"""Market-state inputs per launch (causal at the decision td = ts + 1, end of slot 1) + same-name burst counts.

Market (all launches in the export, re-created duplicates dropped):
  a launch's result is visible at its exit  ts + 2 + secs  (gap launches / NaN ret never visible)
  mk_rug15/30/60  rug share (ret < -0.4) of results that became visible in [td - w, td)
  mk_n15/30/60    number of those visible results
  mk_rate10       launches created in [ts - 600, ts], earlier in the feed than this one (gap launches count)
  mk_ret60        mean clip(ret,-1,1) of results visible in the last 60 min  (stand-in for 'top-scored coins' ret,
                  which would need the previous model's scores on every launch: not done)
Burst counts (option 4): nm_c2/5/10, sy_c2/5/10 = earlier launches with the same folded name / symbol created in the
last N min (any result, visible or not).
Writes mkt.parquet (mint + columns).
"""
import numpy as np, pandas as pd
R = '/root/aiden-bot/research/rugwave'
X = pd.read_parquet(f'{R}/feats.parquet', columns=['mint', 'ts', 'order', 'recreated', 'ret', 'secs', 'gap', 'k_nm', 'k_sy'])
X = X[~X.recreated].sort_values(['ts', 'order']).reset_index(drop=True)
ts = X.ts.to_numpy(np.int64); n = len(X)
ok = (~X.gap.fillna(False) & X.ret.notna()).to_numpy()
vis = (ts + 2 + X.secs.fillna(120).to_numpy(float))[ok]
rug = (X.ret.to_numpy(float) < -0.4)[ok]
rr = np.clip(X.ret.to_numpy(float), -1, 1)[ok]
o = np.argsort(vis, kind='stable'); vis, rug, rr = vis[o], rug[o], rr[o]
cr = np.r_[0, np.cumsum(rug)]; cs = np.r_[0, np.cumsum(rr)]
td = ts + 1.0
j = np.searchsorted(vis, td, 'left')            # visible strictly before td
out = {'mint': X.mint.values}
for w in (15, 30, 60):
    i = np.searchsorted(vis, td - w * 60, 'left')
    cnt = j - i
    out[f'mk_n{w}'] = cnt.astype(float)
    out[f'mk_rug{w}'] = np.where(cnt > 0, (cr[j] - cr[i]) / np.maximum(cnt, 1), np.nan)
    if w == 60: out['mk_ret60'] = np.where(cnt > 0, (cs[j] - cs[i]) / np.maximum(cnt, 1), np.nan)
# launch rate: rows are in feed order (ts, order) -> earlier rows with ts >= ts - 600
lo = np.searchsorted(ts, ts - 600, 'left')
out['mk_rate10'] = (np.arange(n) - lo).astype(float)
# burst counts per key
for key, p in (('k_nm', 'nm'), ('k_sy', 'sy')):
    for N in (2, 5, 10):
        out[f'{p}_c{N}'] = np.zeros(n)
    k = X[key].to_numpy(object)
    for kk, ix in pd.Series(np.arange(n)).groupby(k).groups.items():
        if kk == '' or len(ix) < 2: continue
        ix = np.sort(np.asarray(ix)); t = ts[ix]
        for N in (2, 5, 10):
            lo = np.searchsorted(t, t - N * 60, 'left')
            out[f'{p}_c{N}'][ix] = np.arange(len(ix)) - lo
M = pd.DataFrame(out)
M.to_parquet(f'{R}/mkt.parquet')
print(M.describe().T.round(3).to_string())
