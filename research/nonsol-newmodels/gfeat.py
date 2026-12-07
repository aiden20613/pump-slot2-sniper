"""facgate/gfeat.py on OUR universe (SOL + non-SOL, shared history): point-in-time gate signs, all known at end of slot 1.
nm1h/nm6h/sy1h/sy6h (same folded name/symbol, earlier launches), dev6h/dev1h (same creator buy), mb (mb_sol_share NaN->0),
ov1h/ovr1h (earlier launches in 1 h sharing >= 2 slot 0-1 non-creator buyers; ovr = rare wallets <= 20 early buys/1 h),
trapT/trapL (trap early buyer, our pit), fac (rug-label factory, our labels), broad (hindsight family label; reporting only).
-> cache/gfeat.parquet"""
import glob, json, time, numpy as np, pandas as pd
NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'
t00 = time.time()
def log(m): print(f'[{time.time()-t00:5.0f}s] {m}', flush=True)
fs = json.load(open(f'{C}/cols_a.json'))
M = pd.read_parquet(f'{C}/MA.parquet')
XC = ['dev_sol', 'k_lay_n1h', 'k_full_n1h', 'k_lay_n6h', 'mb_sol_share', 'mb_wallets', 'nmf_n60', 's_rsr_sol']
X = np.load(f'{C}/XA.npy', mmap_mode='r'); ix = [fs.index(c) for c in XC]
A = np.empty((len(M), len(ix)))
for a in range(0, len(M), 200000): A[a:a + 200000] = np.asarray(X[a:a + 200000])[:, ix]
G = M[['mint', 'day', 'ts', 'ret', 'secs', 'nonsol', 'established', 'qgroup', 'crash']].copy()
for j, c in enumerate(XC): G['x_' + c] = A[:, j]
G['s_rsr_sol'] = G.x_s_rsr_sol
assert not G.mint.duplicated().any()
F = pd.read_parquet(f'{C}/feats.parquet', columns=['mint', 'k_nm', 'k_sy']).drop_duplicates('mint').set_index('mint')
G['k_nm'] = G.mint.map(F.k_nm).fillna(''); G['k_sy'] = G.mint.map(F.k_sy).fillna('')
ts = G.ts.to_numpy(np.int64)
def win_count(key, valid, w):
    out = np.zeros(len(G), np.int32)
    k, _ = pd.factorize(key); k = k.astype(np.int64)
    v = np.nonzero(valid)[0]; kk = k[v] * (1 << 32) + ts[v]; o = np.argsort(kk, kind='stable'); s = kk[o]
    q = k[v] * (1 << 32) + ts[v]
    out[v] = np.searchsorted(s, q, 'left') - np.searchsorted(s, q - w, 'left')
    return out
for nm, col in (('nm', 'k_nm'), ('sy', 'k_sy')):
    val = (G[col] != '').to_numpy()
    G[f'{nm}1h'] = win_count(G[col], val, 3600); G[f'{nm}6h'] = win_count(G[col], val, 6 * 3600)
dv = np.round(G.x_dev_sol.to_numpy(), 4)
G['dev6h'] = win_count(pd.Series(dv), (dv >= 0.01), 6 * 3600); G['dev1h'] = win_count(pd.Series(dv), (dv >= 0.01), 3600)
G['lay1h'] = G.x_k_lay_n1h; G['full1h'] = G.x_k_full_n1h; G['lay6h'] = G.x_k_lay_n6h; G['mb'] = G.x_mb_sol_share.fillna(0)
log('counts done')
E = pd.concat([pd.read_parquet(f, columns=['mint', 'wallet', 't0', 'rel']) for f in sorted(glob.glob(f'{C}/early/*.parquet'))
               if f.split('/')[-1][:10] >= '2026-10-23'], ignore_index=True)
E = E[E.mint.isin(G.mint)].drop_duplicates(['mint', 'wallet'])
E['ts'] = E.mint.map(G.set_index('mint').ts).astype(np.int64)
wid, _ = pd.factorize(E.wallet); E['w'] = wid.astype(np.int64)
k = E.w.to_numpy() * (1 << 32) + E.ts.to_numpy(); s = np.sort(k)
E['wn1h'] = np.searchsorted(s, k, 'left') - np.searchsorted(s, k - 3600, 'left')
E['day'] = pd.to_datetime(E.ts, unit='s').dt.strftime('%Y-%m-%d')
mid, mints = pd.factorize(E.mint); E['m'] = mid
log(f'early rows {len(E)} launches {E.mint.nunique()}')
res = {}
for rare in (False, True):
    out = np.zeros(len(mints), np.int32)
    EE = E[E.wn1h <= 20] if rare else E
    for d in sorted(EE.day.unique()):
        t1 = pd.Timestamp(d).value // 10**9
        cur = EE[EE.day == d][['m', 'w', 'ts']]
        prev = EE[(EE.ts >= t1 - 3600) & (EE.ts < t1 + 86400)][['m', 'w', 'ts']]
        P = cur.merge(prev, on='w', suffixes=('', '_j'))
        P = P[(P.ts_j < P.ts) & (P.ts_j >= P.ts - 3600)]
        c = P.groupby(['m', 'm_j']).size()
        c = c[c >= 2].reset_index().groupby('m').size()
        out[c.index.to_numpy()] = c.to_numpy()
    res['ovr1h' if rare else 'ov1h'] = pd.Series(out, index=mints)
    log(f'overlap rare={rare} done')
for c, s_ in res.items(): G[c] = G.mint.map(s_).fillna(0).astype(np.int32)
G['n_early'] = G.mint.map(E.groupby('mint').size()).fillna(0).astype(np.int32)
P = pd.read_parquet(f'{C}/pit.parquet', columns=['mint', 'n_past', 'm_ret', 'lose_sh'])
G['trapT'] = G.mint.isin(P[(P.n_past >= 10) & (P.m_ret <= -0.4)].mint)
G['trapL'] = G.mint.isin(P[(P.n_past >= 10) & (P.lose_sh >= 0.6)].mint)
L = pd.read_parquet(f'{C}/labels.parquet', columns=['mint', 'fac']).drop_duplicates('mint').set_index('mint')
G['fac'] = G.mint.map(L.fac)
f = G.fac.fillna(0).to_numpy() > 0
def near(key, valid, need):
    k, _ = pd.factorize(key); k = k.astype(np.int64)
    sel = np.nonzero(valid & f)[0]; s = np.sort(k[sel] * (1 << 32) + ts[sel])
    q = k * (1 << 32) + ts
    n = np.searchsorted(s, q + 3 * 3600, 'right') - np.searchsorted(s, q - 3 * 3600, 'left') - f.astype(int)
    return valid & (n >= need)
G['broad'] = (f | near(G.k_nm, (G.k_nm != '').to_numpy(), 1) | near(pd.Series(dv), dv >= 0.5, 2)).astype(float)
G = G.drop(columns=[c for c in G.columns if c.startswith('x_') and c not in ('x_s_rsr_sol', 'x_dev_sol', 'x_mb_wallets', 'x_nmf_n60')])
G.to_parquet(f'{C}/gfeat.parquet', index=False)
log('saved')
for ns in (False, True):
    g = G[G.nonsol == ns]
    print('nonsol' if ns else 'SOL', len(g), {c: round(float((g[c].astype(float) > 0).mean()), 4) for c in ('trapT', 'ovr1h', 'fac', 'broad')},
          'mb>=0.5', round(float((g.mb >= 0.5).mean()), 4), 'nm6h>=10', round(float((g.nm6h >= 10).mean()), 4), 'ovr1h>=3', round(float((g.ovr1h >= 3).mean()), 4))
