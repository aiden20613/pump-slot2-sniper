"""Repeat-wallet input variants, point-in-time (engine rules: src/engine.rs rw_feats; presence pushed at the launch's t0,
results revealed at t0 + 150 s as r1 = clip(ret,-1,1), crash = r1 < -0.4; windows 1 h / 6 h; >= 3 revealed).
Early buyers = research/traps/cache/early (slot <= create slot + 1, creator/create signer excluded), universe = learner
launches (ML.parquet, gap launches already dropped) + 4 Dec replay rows (M1204, outcomes out_1204).
Outputs cache/rwx.parquet: one row per launch (ML order, then M1204 order) with
  re_max_1h/re_max_6h/re_ret_6h/re_crash_6h   : re-implementation of the live inputs (validation vs XL)
  rwD_ret_6h, rwD_crash_6h                     : D = busiest wallet EXCLUDING buy-everything wallets (c1 > 20 or c6 > 60)
  rwA_ret_6h, rwA_crash_6h, rwA_crsol_sh       : B = all early buyers, SOL-weighted (wallets with >= 3 revealed)
  own_wmean, own_worst, own_best, own_lose_sh  : C = wallets' OWN results (last 20 known, traps/cache/pit.parquet)
Rows before 23 Oct (no early-buyer cache): B/C NaN; D = live value when no wallet would be excluded (rw_max_1h <= 20 and
rw_max_6h <= 60 -> identical by definition), else NaN."""
import glob, json, numpy as np, pandas as pd
T = '/root/aiden-bot/research/traps/cache'; O = '/root/aiden-bot/research/rwfix/cache'
fs = json.load(open(f'{T}/cols_l.json'))
ML = pd.read_parquet(f'{T}/ML.parquet', columns=['mint', 'day', 'ts', 'ret'])
M4 = pd.read_parquet(f'{T}/M1204.parquet'); O4 = pd.read_parquet(f'{T}/out_1204.parquet').drop_duplicates('mint').set_index('mint')
M4 = M4.assign(ret=M4.mint.map(O4.ret))
U = pd.concat([ML[['mint', 'day', 'ts', 'ret']], M4[['mint', 'day', 'ts', 'ret']]], ignore_index=True)
U['ri'] = np.arange(len(U))
print('universe', len(U), 'dup mints', U.mint.duplicated().sum())
Uu = U.drop_duplicates('mint').set_index('mint')
E = pd.concat([pd.read_parquet(f, columns=['mint', 'wallet', 't0', 'rel', 'early_sol']) for f in sorted(glob.glob(f'{T}/early/*.parquet'))],
              ignore_index=True)
E['ord'] = np.arange(len(E))
E = E.drop_duplicates(['mint', 'wallet'])
E = E[E.mint.isin(Uu.index)].copy()
E['t'] = E.mint.map(Uu.ts).astype(np.int64)
print('early rows in universe', len(E), 'launches', E.mint.nunique(), 'first day', Uu.day[E.mint].min())
B0 = 1_780_000_000; SH = np.int64(1 << 28)
wid, _ = pd.factorize(E.wallet); wid = wid.astype(np.int64); t = E.t.to_numpy(np.int64) - B0
# presence windows (launches seen before t; same-second launches excluded)
ks = np.sort(wid * SH + t)
c6 = np.searchsorted(ks, wid * SH + t, 'left') - np.searchsorted(ks, wid * SH + t - 21600, 'right')
c1 = np.searchsorted(ks, wid * SH + t, 'left') - np.searchsorted(ks, wid * SH + t - 3600, 'right')
# revealed results: rt = t0 + 150, only launches with a finite outcome
ret = E.mint.map(Uu.ret).to_numpy(float); okr = np.isfinite(ret)
r1 = np.clip(ret, -1, 1); cr = (r1 < -0.4).astype(float)
ev = np.nonzero(okr)[0]; ek = wid[ev] * SH + t[ev] + 150; o = np.argsort(ek, kind='stable'); ev = ev[o]; ek = ek[o]
cs = lambda x: np.concatenate([[0.0], np.cumsum(x)])
Cr = cs(r1[ev]); Cc = cs(cr[ev])
hi = np.searchsorted(ek, wid * SH + t, 'right'); lo = np.searchsorted(ek, wid * SH + t - 21600, 'right')
n6 = hi - lo
with np.errstate(invalid='ignore', divide='ignore'):
    m6 = np.where(n6 > 0, (Cr[hi] - Cr[lo]) / n6, np.nan); k6 = np.where(n6 > 0, (Cc[hi] - Cc[lo]) / n6, np.nan)
E['c1'] = c1; E['c6'] = c6; E['n6'] = n6; E['m6'] = m6; E['k6'] = k6
E = E.sort_values(['mint', 'rel', 'ord'], kind='stable')

def busiest(D):
    """first wallet (buy order ~ rel, then file order) at the max c6 (> 0) per mint -> its m6/k6 if n6 >= 3"""
    D = D[D.c6 > 0]
    i = D.groupby('mint', sort=False).c6.idxmax()   # idxmax = first occurrence in current (buy) order
    S = D.loc[i.values, ['mint', 'n6', 'm6', 'k6']].set_index('mint')
    ok = S.n6 >= 3
    return S.m6.where(ok), S.k6.where(ok)
R = pd.DataFrame(index=pd.Index(E.mint.unique(), name='mint'))
g = E.groupby('mint', sort=False)
R['re_max_1h'] = g.c1.max(); R['re_max_6h'] = g.c6.max()
R['re_ret_6h'], R['re_crash_6h'] = busiest(E)
R['rwD_ret_6h'], R['rwD_crash_6h'] = busiest(E[(E.c1 <= 20) & (E.c6 <= 60)])
# B: all early buyers, SOL-weighted
K = E[E.n6 >= 3].copy(); w = K.early_sol.clip(lower=0)
K['wr'] = w * K.m6; K['wk'] = w * K.k6; K['w'] = w; K['bad'] = np.where(K.k6 >= 0.5, w, 0.0)
gk = K.groupby('mint')
with np.errstate(invalid='ignore', divide='ignore'):
    R['rwA_ret_6h'] = gk.wr.sum() / gk.w.sum().replace(0, np.nan)
    R['rwA_crash_6h'] = gk.wk.sum() / gk.w.sum().replace(0, np.nan)
tot = g.early_sol.sum()
R['rwA_crsol_sh'] = (gk.bad.sum().reindex(R.index).fillna(0) / tot.replace(0, np.nan))
# C: own results (pit: last-20 clipped mean m_ret, n_past known before t0)
P = pd.read_parquet(f'{T}/pit.parquet', columns=['mint', 'wallet', 'early_sol', 'n_past', 'm_ret'])
P = P[P.mint.isin(Uu.index)].drop_duplicates(['mint', 'wallet'])
ptot = P.groupby('mint').early_sol.sum()
Q = P[P.n_past >= 5].copy(); Q['w'] = Q.early_sol.clip(lower=0); Q['wx'] = Q.w * Q.m_ret
Q['los'] = np.where((Q.n_past >= 10) & (Q.m_ret <= -0.4), Q.w, 0.0)
gq = Q.groupby('mint')
C = pd.DataFrame({'own_wmean': gq.wx.sum() / gq.w.sum().replace(0, np.nan), 'own_worst': gq.m_ret.min(), 'own_best': gq.m_ret.max()})
C = C.reindex(ptot.index); C['own_lose_sh'] = (gq.los.sum().reindex(ptot.index).fillna(0) / ptot.replace(0, np.nan))
R = R.join(C, how='outer')
# align to the universe rows
X = U.join(R, on='mint')
first = Uu.day[E.mint].min()
early_days = X.day < first
# launches on/after the first cache day without early buyers: counts 0, rest NaN (as the engine: no buyers -> 0/0/0/NaN/NaN)
for c in ('re_max_1h', 're_max_6h'): X.loc[~early_days, c] = X.loc[~early_days, c].fillna(0)
X.loc[~early_days, 'rwA_crsol_sh'] = X.loc[~early_days, 'rwA_crsol_sh']   # NaN when no early SOL
X.loc[~early_days, 'own_lose_sh'] = X.loc[~early_days, 'own_lose_sh']
# D before the cache: live value when no wallet would be excluded
XL = np.load(f'{T}/XL.npy', mmap_mode='r'); X4 = np.load(f'{T}/X1204.npy')[:, :len(fs)]
j = {c: fs.index(c) for c in ('rw_max_1h', 'rw_max_6h', 'rw_ret_6h', 'rw_crash_6h')}
LV = np.vstack([np.asarray(XL[:, [j['rw_max_1h'], j['rw_max_6h'], j['rw_ret_6h'], j['rw_crash_6h']]]),
                X4[:, [j['rw_max_1h'], j['rw_max_6h'], j['rw_ret_6h'], j['rw_crash_6h']]]])
X[['lv_max_1h', 'lv_max_6h', 'lv_ret_6h', 'lv_crash_6h']] = LV
pre = early_days.to_numpy(); keep = pre & (LV[:, 0] <= 20) & (LV[:, 1] <= 60)
X.loc[pre, ['rwD_ret_6h', 'rwD_crash_6h']] = np.nan
X.loc[keep, 'rwD_ret_6h'] = LV[keep, 2]; X.loc[keep, 'rwD_crash_6h'] = LV[keep, 3]
X.to_parquet(f'{O}/rwx.parquet', index=False)
# validation of the re-implementation vs the learner matrix (days >= 24 Oct: full 6 h history)
V = X[X.day >= '2026-10-24']
def agree(a, b, tol=1e-9):
    a = V[a].to_numpy(float); b = V[b].to_numpy(float)
    both_nan = np.isnan(a) & np.isnan(b); eq = np.abs(a - b) <= tol
    return 100 * (both_nan | eq).mean()
print('VALIDATION (days 24 Oct-4 Dec, % rows equal to the live/learner input):')
for a, b in (('re_max_1h', 'lv_max_1h'), ('re_max_6h', 'lv_max_6h'), ('re_ret_6h', 'lv_ret_6h'), ('re_crash_6h', 'lv_crash_6h')):
    print(f'  {a:14s} {agree(a, b):6.2f}%   within 1: {100*np.mean(np.abs(V[a]-V[b])<=1) if "max" in a else float("nan"):6.2f}%')
print('  rank corr re_crash vs live', V[['re_crash_6h', 'lv_crash_6h']].corr('spearman').iloc[0, 1])
print('  D changed vs live crash (rows with any value):', 100 * np.mean(np.abs(V.rwD_crash_6h.fillna(-9) - V.lv_crash_6h.fillna(-9)) > 1e-9))
print(X[['re_ret_6h', 'rwD_ret_6h', 'rwD_crash_6h', 'rwA_ret_6h', 'rwA_crash_6h', 'rwA_crsol_sh', 'own_wmean', 'own_worst', 'own_best',
         'own_lose_sh']][X.day >= '2026-10-24'].describe().T.round(3).to_string())
