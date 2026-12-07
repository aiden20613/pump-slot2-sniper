"""I2 RICHER NAME-COPY inputs (26), per launch of cache/targets.parquet, all known at the create time (<= end of slot 1):
 for key in name (folded, learner fold()), symbol (folded):  <k>_n1h/_n6h/_n24h  earlier launches with the same key
   <k>_p20/_p50   earlier copies (24 h) that ALREADY reached 20 / 50 real SOL in curve, counted only once that moment has passed
   <k>_t5min/_t20min/_t50min  fastest seconds-to-5/20/50 SOL among fully observed copies (create + 130 s before now, last 24 h)
   <k>_t20med     median seconds-to-20 SOL of those copies (never reached = 130 s)
   <k>_lpeak/_lret  last fully revealed copy (create + 150 s before now): its peak curve SOL (first 130 s) and its +30/-20/120 s ret
 creator: cr_n1h/_n6h/_n24h relaunches, cr_p50 creator's earlier coins that already reached 50 SOL (24 h)
Milestones from sim_l3.py (own relay TradeEvents, first 130 s only). Images skipped: no image hashes before 28 Nov.
-> cache/nc.parquet (mint + 26 cols, rows = targets order)
"""
import glob, sys, time, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/learner')
from f1_daily import fold  # noqa: E402  (read-only import of the live learner's homoglyph fold)
S = '/root/aiden-bot/research/skidea/cache'
t0 = time.time()
T = pd.read_parquet(f'{S}/targets.parquet')
fs = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if '2026-12-02' not in f]
fs += ['/root/aiden-bot/research/hotfix/ext/pl/launches/2026-12-02.parquet']
L = pd.concat([pd.read_parquet(f, columns=['mint', 'name', 'symbol', 'creator']) for f in fs]).drop_duplicates('mint')
T = T.merge(L, on='mint', how='left')
Sm = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/sim/*.parquet'))]).set_index('mid')
for c in ('t5', 't20', 't50', 'peak'): T[c] = Sm[c].reindex(T.mid).to_numpy()
T['peak'] = T.peak.fillna(0.0)
T['ret'] = T.ret.astype(float)
print('loaded', len(T), f'{time.time()-t0:.0f}s', flush=True)
T['k_name'] = [fold(x) for x in T.name.fillna('')]; T['k_sym'] = [fold(x) for x in T.symbol.fillna('')]
T['k_cr'] = T.creator.fillna('')
print('folded', f'{time.time()-t0:.0f}s', flush=True)
n = len(T); ts_all = T.ts.to_numpy(np.float64)
out = {}

def group_feats(key, p, full):
    cols = [f'{p}_n1h', f'{p}_n6h', f'{p}_n24h', f'{p}_p50'] + ([f'{p}_p20', f'{p}_t5min', f'{p}_t20min', f'{p}_t50min',
                                                                  f'{p}_t20med', f'{p}_lpeak', f'{p}_lret'] if full else [])
    O = {c: np.zeros(n) for c in cols}
    for c in cols:
        if c.endswith(('min', 'med', 'lpeak', 'lret')): O[c][:] = np.nan
    g = pd.Series(np.arange(n)).groupby(T[key].to_numpy(object))
    for kk, ix in g.groups.items():
        if kk == '' or len(ix) < 2: continue
        ix = np.asarray(ix); ts = ts_all[ix]; o = np.argsort(ts, kind='stable'); ix = ix[o]; ts = ts[o]
        for h, c in ((3600, 'n1h'), (21600, 'n6h'), (86400, 'n24h')):
            O[f'{p}_{c}'][ix] = np.searchsorted(ts, ts, 'left') - np.searchsorted(ts, ts - h, 'left')
        old = np.searchsorted(ts, ts - 86400, 'left')
        for x, c in ((50, 'p50'), (20, 'p20')):
            if c == 'p20' and not full: continue
            tx = T[f't{x}'].to_numpy()[ix]
            r = np.sort(ts + tx)   # reveal time; NaN (never) sorts last
            cf = np.concatenate([[0], np.cumsum(np.isfinite(tx))])   # reached copies older than 24 h (all revealed by now)
            O[f'{p}_{c}'][ix] = np.searchsorted(r, ts, 'left') - cf[old]
        if not full: continue
        t5 = T.t5.to_numpy()[ix]; t20 = T.t20.to_numpy()[ix]; t50 = T.t50.to_numpy()[ix]
        pk = T.peak.to_numpy()[ix]; rt = T.ret.to_numpy()[ix]
        hi = np.searchsorted(ts, ts - 130, 'right'); hi2 = np.searchsorted(ts, ts - 150, 'right')
        for j in range(len(ix)):
            a, b = old[j], hi[j]
            if b > a:
                w5, w20, w50 = t5[a:b], t20[a:b], t50[a:b]
                if np.isfinite(w5).any(): O[f'{p}_t5min'][ix[j]] = np.nanmin(w5)
                if np.isfinite(w20).any(): O[f'{p}_t20min'][ix[j]] = np.nanmin(w20)
                if np.isfinite(w50).any(): O[f'{p}_t50min'][ix[j]] = np.nanmin(w50)
                O[f'{p}_t20med'][ix[j]] = np.median(np.where(np.isfinite(w20), w20, 130.0))
            if hi2[j] > old[j]:
                O[f'{p}_lpeak'][ix[j]] = pk[hi2[j] - 1]; O[f'{p}_lret'][ix[j]] = rt[hi2[j] - 1]
    out.update(O); print(p, 'done', f'{time.time()-t0:.0f}s', flush=True)

group_feats('k_name', 'nc_nm', True)
group_feats('k_sym', 'nc_sy', True)
group_feats('k_cr', 'nc_cr', False)
R = pd.DataFrame(out); R.insert(0, 'mint', T.mint.to_numpy())
R.to_parquet(f'{S}/nc.parquet'); print('cols', len(R.columns) - 1, R.notna().mean().round(3).to_dict(), flush=True)
