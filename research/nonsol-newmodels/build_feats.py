"""Build the family inputs for SOL + non-SOL launches in ONE causal universe (history shared), from our relay extraction (xd.py).
stage new  : learner/f1fix_daily.py build_new + matrix (imported read-only) on our cache/launch tables -> cache/XA.npy (146 V1F
             inputs, learner column order) + cache/MA.parquet (mint, day, ts, ret, secs, nonsol, established, qgroup, s_rsr_sol, crash)
stage hist : traps/hist.py point-in-time own-PnL history over our early/ (from 23 Oct like traps) -> cache/pit.parquet, wfeat.parquet
stage rw   : rwfix/rwfeat.py rule D (busiest early wallet excluding c1>20 / c6>60, results at t0+150, >= 3 revealed) + R0 re-impl
stage xa   : XA ++ 7 TW ++ 2 rwD -> cache/XA.npy (155 cols, cols_a.json)
Run after labels.py + feats2.py (fac/ copies with facenv -> our cache)."""
import sys, os, glob, json, time
import numpy as np, pandas as pd
NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'
sys.path.insert(0, '/root/aiden-bot/learner')
t00 = time.time()
def log(m): print(f'[{time.time()-t00:6.0f}s] {m}', flush=True)
LF = sorted(glob.glob(f'{NM}/launches/*.parquet'))
TW = ['tw_known', 'tw_worst', 'tw_best', 'tw_wmean', 'tw_lose_sh', 'tw_ntrap', 'tw_fixed']

def st_new():
    import f1fix_daily as L
    FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
    NF = L.build_new(C, LF)
    NF.to_parquet(f'{C}/newf.parquet')
    Xm, Mk = L.matrix(C, LF, FP, NF)
    fs = FP + L.FAST + L.NEW + L.F2
    assert fs == json.load(open('/root/aiden-bot/research/traps/cache/cols_l.json'))
    ex = pd.concat([pd.read_parquet(f, columns=['mint', 'secs', 's_rsr_sol', 'nonsol', 'established', 'qgroup', 'crash', 'why', 'curve_end'])
                    for f in LF]).drop_duplicates('mint')
    Mk = Mk.merge(ex, on='mint', how='left')
    np.save(f'{C}/X146.npy', Xm); Mk.to_parquet(f'{C}/MA.parquet'); json.dump(fs, open(f'{C}/cols_146.json', 'w'))
    log(f'X146 {Xm.shape}; non-SOL rows {int(Mk.nonsol.sum())}')

def st_hist():
    E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{C}/early/*.parquet')) if os.path.basename(f)[:10] >= '2026-10-23'],
                  ignore_index=True).drop_duplicates(['mint', 'wallet'])
    log(f'early rows {len(E)} launches {E.mint.nunique()} wallets {E.wallet.nunique()}')
    B = 1_780_000_000; SH = np.int64(1 << 28)
    wid, _ = pd.factorize(E.wallet); wid = wid.astype(np.int64)
    t0 = E.t0.to_numpy(np.int64) - B; kt = E.known_ts.to_numpy(np.int64) - B
    ok = (E.sol_in.to_numpy() > 0) & np.isfinite(E.own_ret.to_numpy())
    r = np.clip(E.own_ret.to_numpy(float), -1, 1)
    ev = np.nonzero(ok)[0]; ek = wid[ev] * SH + kt[ev]; o = np.argsort(ek, kind='stable'); ev = ev[o]; ek = ek[o]
    cs = lambda x: np.concatenate([[0.0], np.cumsum(x)])
    Cn = cs(np.ones(len(ev))); Cr = cs(r[ev]); Cin = cs(E.sol_in.to_numpy(float)[ev]); Cout = cs((E.sol_out + E.mark).to_numpy(float)[ev])
    Clo = cs((r[ev] <= -0.4).astype(float))
    qk = wid * SH + t0; st = np.searchsorted(ek, wid * SH, 'left'); ix = np.searchsorted(ek, qk, 'left')
    n = Cn[ix] - Cn[st]; E['n_past'] = n.astype(np.int32)
    NL = 20; s2 = np.maximum(st, ix - NL); n2 = ix - s2
    with np.errstate(invalid='ignore', divide='ignore'):
        E['m_all'] = np.where(n > 0, (Cr[ix] - Cr[st]) / n, np.nan)
        E['m_ret'] = np.where(n2 > 0, (Cr[ix] - Cr[s2]) / n2, np.nan)
        E['w_ret'] = np.where(n2 > 0, (Cout[ix] - Cout[s2]) / (Cin[ix] - Cin[s2]) - 1, np.nan)
        E['lose_sh'] = np.where(n2 > 0, (Clo[ix] - Clo[s2]) / n2, np.nan)
    sz = np.round(E.early_sol.to_numpy(float), 4)
    kid, _ = pd.factorize(pd.Series(wid).astype(str) + '_' + pd.Series(sz).astype(str)); kid = kid.astype(np.int64)
    k2 = kid * SH + t0; o2 = np.argsort(k2, kind='stable'); k2s = k2[o2]
    st2 = np.searchsorted(k2s, kid * SH, 'left'); E['same_n'] = (np.searchsorted(k2s, k2, 'left') - st2).astype(np.int32)
    E['same_n24'] = (np.searchsorted(k2s, k2, 'left') - np.searchsorted(k2s, kid * SH + t0 - 86400, 'left')).astype(np.int32)
    k3 = wid * SH + t0; k3s = np.sort(k3)
    E['n24'] = (np.searchsorted(k3s, k3, 'left') - np.searchsorted(k3s, wid * SH + t0 - 86400, 'left')).astype(np.int32)
    P = E[['mint', 'wallet', 't0', 'rel', 'early_sol', 'own_ret', 'known_ts', 'n_past', 'm_ret', 'm_all', 'w_ret', 'lose_sh', 'same_n', 'same_n24', 'n24']]
    P.to_parquet(f'{C}/pit.parquet', index=False)
    K = P[P.n_past >= 5].copy(); sol = K.early_sol.clip(lower=0)
    K['wx'] = sol * K.m_ret; K['los'] = np.where(K.m_ret <= -0.3, sol, 0.0); K['trap'] = ((K.n_past >= 10) & (K.m_ret <= -0.4)).astype(float)
    g = K.groupby('mint')
    W = pd.DataFrame({'tw_known': g.size(), 'tw_worst': g.m_ret.min(), 'tw_best': g.m_ret.max(),
                      'tw_wmean': g.wx.sum() / g.early_sol.sum().replace(0, np.nan), 'tw_ntrap': g.trap.sum()})
    tot = P.groupby('mint').early_sol.sum()
    W['tw_lose_sh'] = (g.los.sum() / tot.reindex(W.index).replace(0, np.nan))
    fx = P[(P.same_n24 >= 5) & (P.early_sol >= 0.01)].groupby('mint').size()
    allm = pd.Index(P.mint.unique())
    W = W.reindex(allm); W['tw_known'] = W.tw_known.fillna(0); W['tw_ntrap'] = W.tw_ntrap.fillna(0)
    W['tw_fixed'] = fx.reindex(allm).fillna(0).to_numpy()
    W.index.name = 'mint'; W.reset_index()[['mint'] + TW].to_parquet(f'{C}/wfeat.parquet', index=False)
    log(f'pit {len(P)} wfeat {len(W)}')

def st_rw():
    U = pd.read_parquet(f'{C}/MA.parquet', columns=['mint', 'day', 'ts', 'ret'])
    Uu = U.drop_duplicates('mint').set_index('mint')
    E = pd.concat([pd.read_parquet(f, columns=['mint', 'wallet', 't0', 'rel', 'early_sol']) for f in sorted(glob.glob(f'{C}/early/*.parquet'))
                   if os.path.basename(f)[:10] >= '2026-10-23'], ignore_index=True)
    E['ord'] = np.arange(len(E)); E = E.drop_duplicates(['mint', 'wallet']); E = E[E.mint.isin(Uu.index)].copy()
    E['t'] = E.mint.map(Uu.ts).astype(np.int64)
    B0 = 1_780_000_000; SH = np.int64(1 << 28)
    wid, _ = pd.factorize(E.wallet); wid = wid.astype(np.int64); t = E.t.to_numpy(np.int64) - B0
    ks = np.sort(wid * SH + t)
    c6 = np.searchsorted(ks, wid * SH + t, 'left') - np.searchsorted(ks, wid * SH + t - 21600, 'right')
    c1 = np.searchsorted(ks, wid * SH + t, 'left') - np.searchsorted(ks, wid * SH + t - 3600, 'right')
    ret = E.mint.map(Uu.ret).to_numpy(float); okr = np.isfinite(ret)
    r1 = np.clip(ret, -1, 1); cr = (r1 < -0.4).astype(float)
    ev = np.nonzero(okr)[0]; ek = wid[ev] * SH + t[ev] + 150; o = np.argsort(ek, kind='stable'); ev = ev[o]; ek = ek[o]
    cs = lambda x: np.concatenate([[0.0], np.cumsum(x)])
    Cr = cs(r1[ev]); Cc = cs(cr[ev])
    hi = np.searchsorted(ek, wid * SH + t, 'right'); lo = np.searchsorted(ek, wid * SH + t - 21600, 'right'); n6 = hi - lo
    with np.errstate(invalid='ignore', divide='ignore'):
        m6 = np.where(n6 > 0, (Cr[hi] - Cr[lo]) / n6, np.nan); k6 = np.where(n6 > 0, (Cc[hi] - Cc[lo]) / n6, np.nan)
    E['c1'] = c1; E['c6'] = c6; E['n6'] = n6; E['m6'] = m6; E['k6'] = k6
    E = E.sort_values(['mint', 'rel', 'ord'], kind='stable')
    def busiest(D):
        D = D[D.c6 > 0]; i = D.groupby('mint', sort=False).c6.idxmax()
        S = D.loc[i.values, ['mint', 'n6', 'm6', 'k6']].set_index('mint'); ok = S.n6 >= 3
        return S.m6.where(ok), S.k6.where(ok)
    R = pd.DataFrame(index=pd.Index(E.mint.unique(), name='mint'))
    g = E.groupby('mint', sort=False); R['re_max_1h'] = g.c1.max(); R['re_max_6h'] = g.c6.max()
    R['re_ret_6h'], R['re_crash_6h'] = busiest(E)
    R['rwD_ret_6h'], R['rwD_crash_6h'] = busiest(E[(E.c1 <= 20) & (E.c6 <= 60)])
    R.reset_index().to_parquet(f'{C}/rwx_raw.parquet', index=False)
    log(f'rw rows {len(R)}')

def st_xa():
    X = np.load(f'{C}/X146.npy', mmap_mode='r'); M = pd.read_parquet(f'{C}/MA.parquet', columns=['mint', 'day'])
    fs = json.load(open(f'{C}/cols_146.json'))
    W = pd.read_parquet(f'{C}/wfeat.parquet').set_index('mint').reindex(M.mint)
    for c in ('tw_known', 'tw_ntrap', 'tw_fixed'): W[c] = W[c].fillna(0)
    R = pd.read_parquet(f'{C}/rwx_raw.parquet').set_index('mint').reindex(M.mint)
    # rwfix rule before 23 Oct (no early cache): D = live value when no wallet would be excluded, else NaN
    early = M.day.to_numpy() < '2026-10-23'
    rwm1 = np.asarray(X[:, fs.index('rw_max_1h')]); rwm6 = np.asarray(X[:, fs.index('rw_max_6h')])
    live_ok = early & (np.nan_to_num(rwm1) <= 20) & (np.nan_to_num(rwm6) <= 60)
    for a, b in (('rwD_ret_6h', 'rw_ret_6h'), ('rwD_crash_6h', 'rw_crash_6h')):
        v = R[a].to_numpy(float).copy(); lv = np.asarray(X[:, fs.index(b)])
        v[early] = np.where(live_ok[early], lv[early], np.nan); R[a] = v
    cols = fs + TW + ['rwD_ret_6h', 'rwD_crash_6h']
    out = np.lib.format.open_memmap(f'{C}/XA.npy', mode='w+', dtype=np.float64, shape=(X.shape[0], len(cols)))
    ex = np.hstack([W[TW].to_numpy(np.float64), R[['rwD_ret_6h', 'rwD_crash_6h']].to_numpy(np.float64)])
    for a in range(0, X.shape[0], 100000):
        b = min(a + 100000, X.shape[0]); out[a:b, :len(fs)] = X[a:b]; out[a:b, len(fs):] = ex[a:b]
    out.flush(); json.dump(cols, open(f'{C}/cols_a.json', 'w')); log(f'XA {out.shape}')

if __name__ == '__main__':
    for s in sys.argv[1:]:
        globals()[f'st_{s}'](); log(f'stage {s} done')
