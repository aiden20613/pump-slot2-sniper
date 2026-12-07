"""Point-in-time FACTORY GATE signs for every SOL launch 9 Oct - 4 Dec (4 Dec to ~13:34 UTC), all known by end of slot 1.
Only launches strictly earlier (ts < t) count; nothing after the decision is used.
  nm1h/nm6h, sy1h/sy6h  earlier launches with the same FOLDED name / symbol (learner fold; homoglyphs, accents, case) in 1 h / 6 h
  dev6h                 earlier launches with exactly the same creator buy (dev_sol rounded 1e-4, dev_sol >= 0.01) in 6 h
  lay1h, full1h, lay6h  V1F inputs k_lay_n1h / k_full_n1h / k_lay_n6h (same launch-tool fingerprint, engine point-in-time)
  mb                    V1F input mb_sol_share (share of slot 0-1 SOL bought in multi-wallet bundled txs), NaN -> 0
  ov1h / ovr1h          earlier launches (1 h) sharing >= 2 slot 0-1 non-creator buyers; ovr = only wallets with <= 20 early
                        buys in the previous 1 h (drops sniper bots that buy everything)
  trapT / trapL         traps definitions: any early buyer with >= 10 known earlier early buys and last-20 own result mean
                        <= -40% (T10_40) / >= 60% of last 20 lost > 40% (L10_60)
-> cache/gfeat.parquet (mint, day, ts, ret, secs, s_rsr_sol, signs..., fac (rug-label factory), broad (hindsight family label))
"""
import glob, json, numpy as np, pandas as pd, time
T = '/root/aiden-bot/research/traps/cache'; C = '/root/aiden-bot/research/facgate/cache'
t00 = time.time()
def log(m): print(f'[{time.time()-t00:5.0f}s] {m}', flush=True)
fs = json.load(open(f'{T}/cols_l.json'))
M = pd.read_parquet(f'{T}/ML.parquet')
O4 = pd.read_parquet(f'{T}/out_1204.parquet').set_index('mint')
M4 = pd.read_parquet(f'{T}/M1204.parquet')
M4 = M4.assign(ret=M4.mint.map(O4.ret), secs=M4.mint.map(O4.secs), s_rsr_sol=np.nan)
XC = ['dev_sol', 'k_lay_n1h', 'k_full_n1h', 'k_lay_n6h', 'mb_sol_share', 'mb_wallets', 'nmf_n60', 's_rsr_sol']
ix = [fs.index(c) for c in XC]
X = np.load(f'{T}/XL.npy', mmap_mode='r')
A = np.empty((len(M), len(ix)))
for a in range(0, len(M), 200000): A[a:a + 200000] = np.asarray(X[a:a + 200000])[:, ix]
X4 = np.load(f'{T}/X1204.npy')[:, ix]
G = pd.concat([M[['mint', 'day', 'ts', 'ret', 'secs']], M4[['mint', 'day', 'ts', 'ret', 'secs']]], ignore_index=True)
V = np.vstack([A, X4]); del A
for j, c in enumerate(XC): G['x_' + c] = V[:, j]
assert not G.mint.duplicated().any()
log(f'rows {len(G)}')
# names
F = pd.read_parquet('/root/aiden-bot/pipeline-fac/cache/feats.parquet', columns=['mint', 'k_nm', 'k_sy']).drop_duplicates('mint')
R = []
for l in open(f'{T}/replay_1204.jsonl'):
    d = json.loads(l); R.append((d['mint'], d.get('k_nm') or '', d.get('k_sy') or ''))
R = pd.DataFrame(R, columns=['mint', 'k_nm', 'k_sy']).drop_duplicates('mint')
N = pd.concat([F, R[~R.mint.isin(F.mint)]]).set_index('mint')
G['k_nm'] = G.mint.map(N.k_nm).fillna(''); G['k_sy'] = G.mint.map(N.k_sy).fillna('')
log(f'names: missing {(G.k_nm == "").mean():.4f}')
ts = G.ts.to_numpy(np.int64)
def win_count(key, valid, w):
    """earlier launches (ts' in [t-w, t)) with the same key"""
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
G['dev6h'] = win_count(pd.Series(dv), (dv >= 0.01), 6 * 3600)
G['dev1h'] = win_count(pd.Series(dv), (dv >= 0.01), 3600)
G['lay1h'] = G.x_k_lay_n1h; G['full1h'] = G.x_k_full_n1h; G['lay6h'] = G.x_k_lay_n6h; G['mb'] = G.x_mb_sol_share.fillna(0)
log('counts done')
# early-wallet group overlap
E = pd.concat([pd.read_parquet(f, columns=['mint', 'wallet', 't0', 'rel']) for f in sorted(glob.glob(f'{T}/early/*.parquet'))], ignore_index=True)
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
# trap wallets (traps definitions)
P = pd.read_parquet(f'{T}/pit.parquet', columns=['mint', 'n_past', 'm_ret', 'lose_sh'])
G['trapT'] = G.mint.isin(P[(P.n_past >= 10) & (P.m_ret <= -0.4)].mint)
G['trapL'] = G.mint.isin(P[(P.n_past >= 10) & (P.lose_sh >= 0.6)].mint)
# labels (hindsight, for reporting only): rug-label factory + broad family label
L = pd.read_parquet('/root/aiden-bot/pipeline-fac/cache/labels.parquet', columns=['mint', 'fac']).set_index('mint')
G['fac'] = G.mint.map(L.fac)          # NaN on 4 Dec (no labels yet)
# broad = factory-labelled, or same folded name / same exact creator buy (>= 0.5 SOL) as >= 1 / >= 2 factory-labelled launches
# within +-3 h (bait copies of a factory family that did not rug themselves)
f = G.fac.fillna(0).to_numpy() > 0
def near(key, valid, need):
    k, _ = pd.factorize(key); k = k.astype(np.int64)
    sel = np.nonzero(valid & f)[0]; s = np.sort(k[sel] * (1 << 32) + ts[sel])
    q = k * (1 << 32) + ts
    n = np.searchsorted(s, q + 3 * 3600, 'right') - np.searchsorted(s, q - 3 * 3600, 'left') - f.astype(int)
    return valid & (n >= need)
G['broad'] = f | near(G.k_nm, (G.k_nm != '').to_numpy(), 1) | near(pd.Series(dv), dv >= 0.5, 2)
G.loc[G.day == '2026-12-04', 'broad'] = np.nan if False else G.loc[G.day == '2026-12-04', 'broad']
G = G.drop(columns=[c for c in G.columns if c.startswith('x_') and c not in ('x_s_rsr_sol', 'x_dev_sol', 'x_mb_wallets', 'x_nmf_n60')])
G.to_parquet(f'{C}/gfeat.parquet', index=False)
log('saved'); print(G.describe().T.to_string())
