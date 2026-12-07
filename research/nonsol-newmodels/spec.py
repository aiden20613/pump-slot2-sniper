"""Factory SPECIALIST (facspec) on our universe.
stage feat: facspec/specfeat.py wave inputs (same rules; our gfeat/early/pit; regime/gate M3 with the S_DET detector) for every
            launch gated by M3 or DP20 under ANY of our detectors (S_DET / N_DET / P_DET) -> cache/spec_feat.parquet
stage train SER SEED: walk-forward specialist (facspec/spec.py params: leaves 15, min leaf 50, lr 0.03, 300 rounds; days < LAST,
            skip days with < 500 gated training rows), FS = 146 V1F + wave inputs
  S_SPEC = trained on SOL M3-gated coins exactly as facspec (facgate gfeat/det_s1, facspec specX + spec_feat); scores OUR non-SOL
           M3-gated (S_DET) rows
  N_SPEC = trained on our non-SOL M3-gated rows (N_DET gate); P_SPEC = pooled SOL + non-SOL gated rows of our universe (P_DET gate)
  -> cache/spec_<SER>_s<SEED>.parquet (mint, sday, tday, which D/L, s) for non-SOL gated rows"""
import glob, json, os, sys, time, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/facgate'); import fg
NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'
BAIT = 'Bgcrbz4BvTdajCbRgAKbwVU4hQcHPYy9Nk5rL9xpA8eu'
t00 = time.time()
def log(m): print(f'[{time.time()-t00:5.0f}s] {m}', flush=True)
DETS = {'S': 'S_DET', 'N': 'N_DET', 'P': 'P_DET'}
def load_g(det):
    G = pd.read_parquet(f'{C}/gfeat.parquet')
    P = pd.read_parquet(f'{C}/det_{det}.parquet', columns=['mint', 'p']).drop_duplicates('mint').set_index('mint').p
    G['dp'] = G.mint.map(P)
    return G.set_index('mint')

def st_feat():
    G = load_g('S_DET')
    gm = np.zeros(len(G), bool)
    for d in DETS.values():
        G['dp'] = G.index.map(pd.read_parquet(f'{C}/det_{d}.parquet', columns=['mint', 'p']).drop_duplicates('mint').set_index('mint').p)
        gm |= (fg.gate(G, 'DP20|MB50|TRAPT') | fg.gate(G, 'DP20')).to_numpy()
    G['dp'] = G.index.map(pd.read_parquet(f'{C}/det_S_DET.parquet', columns=['mint', 'p']).drop_duplicates('mint').set_index('mint').p)
    G = G.drop(columns=[c for c in ('k_sy', 'qgroup', 'sy1h', 'sy6h', 'lay1h', 'full1h', 'lay6h', 'ov1h', 'n_early') if c in G.columns])
    ts = G.ts.to_numpy(np.int64); ret = G.ret.to_numpy(float); secs = G.secs.to_numpy(float)
    known = np.where(np.isfinite(secs) & (secs < 120), ts + 2 + np.nan_to_num(secs), ts + 150).astype(np.int64)
    known = np.where(np.isfinite(ret), known, np.int64(1 << 40))
    tp = ret >= 0.28; rug = ret < -0.4
    tgt = np.nonzero(gm)[0]
    log(f'launches {len(G)} target rows {len(tgt)}')
    F = pd.DataFrame(index=G.index[tgt]); S = np.int64(1 << 32); B0 = 1_780_000_000
    def key_feats(key, valid, p):
        k, _ = pd.factorize(key); k = k.astype(np.int64)
        v = np.nonzero(valid)[0]; kk = k[v] * S + (ts[v] - B0); o = np.argsort(kk, kind='stable'); v = v[o]; kk = kk[o]
        out = np.full((len(tgt), 17), np.nan)
        for j, i in enumerate(tgt):
            if not valid[i]: continue
            q = k[i] * S + (ts[i] - B0)
            lo = np.searchsorted(kk, q - 21600, 'left'); hi = np.searchsorted(kk, q, 'left')
            r = out[j]; r[3] = hi - lo
            if hi == lo: r[[0, 1, 2, 6]] = 0; continue
            idx = v[lo:hi]; t = ts[idx]; dt_ = ts[i] - t
            r[0] = (dt_ <= 600).sum(); r[1] = (dt_ <= 1800).sum(); r[2] = (dt_ <= 3600).sum()
            r[4] = dt_.max() / 60; r[5] = dt_.min()
            kn = idx[known[idx] < ts[i]]; r[6] = len(kn)
            if len(kn) == 0: continue
            kr = np.clip(ret[kn], -1, 1); r[7] = kr[-1]; r[8] = kr[-3:].mean(); r[9] = kr[-5:].mean()
            r[10] = tp[kn].mean(); r[11] = rug[kn].mean()
            pt = kn[tp[kn]]
            if len(pt): r[12] = secs[pt[-1]]
            r[13] = ts[i] - known[kn].max()
            b = tp[kn][-4:].astype(int); r[14] = np.abs(np.diff(b)).sum() if len(b) > 1 else 0
            r[15] = tp[kn][-1]; r[16] = rug[kn][-1]
        names = ['n10', 'n30', 'n60', 'n6h', 'since_first_m', 'gap_s', 'nknown', 'last1', 'mean3', 'mean5', 'tpsh', 'rugsh',
                 'last_tp_secs', 'last_known_age', 'switch4', 'last_tp', 'last_rug']
        for c, n in enumerate(names): F[f'{p}_{n}'] = out[:, c]
        log(f'key {p} done')
    key_feats(G.k_nm.fillna(''), (G.k_nm.fillna('') != '').to_numpy(), 'wn')
    dv = np.round(G.x_dev_sol.to_numpy(float), 4)
    key_feats(pd.Series(dv), np.nan_to_num(dv) >= 0.01, 'wd')
    E = pd.concat([pd.read_parquet(f, columns=['mint', 'wallet', 't0', 'rel', 'early_sol']) for f in sorted(glob.glob(f'{C}/early/*.parquet'))
                   if f.split('/')[-1][:10] >= '2026-10-23'], ignore_index=True)
    E = E[E.mint.isin(G.index)].drop_duplicates(['mint', 'wallet'])
    E['ts'] = E.mint.map(G.ts).astype(np.int64)
    wid, _ = pd.factorize(E.wallet); E['w'] = wid.astype(np.int64)
    E = E.sort_values(['ts'], kind='stable')
    kw = E.w.to_numpy() * S + (E.ts.to_numpy() - B0); s_ = np.sort(kw)
    E['wn1h'] = np.searchsorted(s_, kw, 'left') - np.searchsorted(s_, kw - 3600, 'left')
    E['prior'] = np.searchsorted(s_, kw, 'left') - np.searchsorted(s_, E.w.to_numpy() * S, 'left')
    tset = set(F.index); ET = E[E.mint.isin(tset)]
    F['bait_sol'] = ET[ET.wallet == BAIT].groupby('mint').early_sol.sum().reindex(F.index).fillna(0)
    P = pd.read_parquet(f'{C}/pit.parquet', columns=['mint', 'wallet', 'n_past', 'm_ret', 'early_sol'])
    P = P[P.mint.isin(tset)]; tr = P[(P.n_past >= 10) & (P.m_ret <= -0.4)]
    F['trap_n'] = tr.groupby('mint').size().reindex(F.index).fillna(0); F['trap_sol'] = tr.groupby('mint').early_sol.sum().reindex(F.index).fillna(0)
    fr = ET[ET.prior == 0]; kn_ = ET[ET.prior > 0]
    F['fresh_n'] = fr.groupby('mint').size().reindex(F.index).fillna(0); F['seen_n'] = kn_.groupby('mint').size().reindex(F.index).fillna(0)
    F['fresh_max'] = fr.groupby('mint').early_sol.max().reindex(F.index).fillna(0); F['fresh_sol'] = fr.groupby('mint').early_sol.sum().reindex(F.index).fillna(0)
    F['has_early'] = F.index.isin(ET.mint.unique()).astype(float)
    EE = E[E.wn1h <= 20][['mint', 'w', 'ts']]; cur = EE[EE.mint.isin(tset)]; L = []
    for d in sorted(pd.to_datetime(cur.ts, unit='s').dt.strftime('%Y-%m-%d').unique()):
        t1 = pd.Timestamp(d).value // 10**9
        c = cur[(cur.ts >= t1) & (cur.ts < t1 + 86400)]; pv = EE[(EE.ts >= t1 - 3600) & (EE.ts < t1 + 86400)]
        J = c.merge(pv, on='w', suffixes=('', '_j')); J = J[(J.ts_j < J.ts) & (J.ts_j >= J.ts - 3600)]
        n = J.groupby(['mint', 'mint_j']).size(); L.append(n[n >= 2].reset_index()[['mint', 'mint_j']])
    L = pd.concat(L, ignore_index=True)
    pos = pd.Series(np.arange(len(G)), index=G.index)
    L['i'] = L.mint.map(pos); L['j'] = L.mint_j.map(pos)
    L['kn'] = known[L.j] < ts[L.i]; L['r'] = np.clip(ret[L.j], -1, 1); L['tp'] = tp[L.j]; L['rug'] = rug[L.j]; L['tj'] = ts[L.j]
    F['ww_n'] = L.groupby('mint').size().reindex(F.index).fillna(0)
    K = L[L.kn].sort_values('tj'); g = K.groupby('mint')
    F['ww_nknown'] = g.size().reindex(F.index).fillna(0); F['ww_mean'] = g.r.mean().reindex(F.index)
    F['ww_last1'] = g.r.last().reindex(F.index); F['ww_tpsh'] = g.tp.mean().reindex(F.index); F['ww_rugsh'] = g.rug.mean().reindex(F.index)
    log(f'wallet links {len(L)}')
    g3 = fg.gate(G, 'DP20|MB50|TRAPT').to_numpy() & np.isfinite(ret)
    gi = np.nonzero(g3)[0]; o = np.argsort(known[gi], kind='stable'); gi = gi[o]; kt = known[gi]
    cs = lambda x: np.concatenate([[0.0], np.cumsum(x)])
    Cn = cs(np.ones(len(gi))); Ct = cs(tp[gi]); Cr = cs(rug[gi]); Cm = cs(np.clip(ret[gi], -1, 1))
    for w in (30, 60):
        hi = np.searchsorted(kt, ts[tgt], 'left'); lo = np.searchsorted(kt, ts[tgt] - 60 * w, 'left'); n = Cn[hi] - Cn[lo]
        with np.errstate(invalid='ignore', divide='ignore'):
            F[f'rg{w}_n'] = n; F[f'rg{w}_tpsh'] = np.where(n > 0, (Ct[hi] - Ct[lo]) / n, np.nan)
            F[f'rg{w}_rugsh'] = np.where(n > 0, (Cr[hi] - Cr[lo]) / n, np.nan); F[f'rg{w}_mean'] = np.where(n > 0, (Cm[hi] - Cm[lo]) / n, np.nan)
    F.index.name = 'mint'; F.reset_index().to_parquet(f'{C}/spec_feat.parquet', index=False)
    log(f'saved {F.shape}')

PRM = dict(objective='regression', learning_rate=0.03, num_leaves=15, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
           bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))
DAYS = pd.date_range('2026-10-30', '2026-11-29').strftime('%Y-%m-%d').tolist()
def st_train(ser, seed):
    seed = int(seed); src = ser[0]
    fs = json.load(open(f'{C}/cols_146.json'))
    SF = pd.read_parquet(f'{C}/spec_feat.parquet').set_index('mint'); wcols = list(SF.columns)
    G = load_g(DETS[src]); gm = fg.gate(G, 'DP20|MB50|TRAPT')
    ca = json.load(open(f'{C}/cols_a.json')); ia = [ca.index(c) for c in fs]
    MA = pd.read_parquet(f'{C}/MA.parquet', columns=['mint']); pos = pd.Series(np.arange(len(MA)), index=MA.mint)
    XA = np.load(f'{C}/XA.npy', mmap_mode='r')
    mine = G.index[gm.to_numpy() & (G.nonsol.to_numpy(bool) if src in 'SN' else np.ones(len(G), bool))]
    ii = pos[mine].to_numpy(); o = np.argsort(ii)
    A = np.empty((len(ii), len(fs))); A[o] = np.asarray(XA[ii[o]])[:, ia]
    Xm = np.hstack([A, SF.reindex(mine)[wcols].to_numpy(float)]); dm = G.loc[mine, 'day'].to_numpy(); ym = np.clip(G.loc[mine, 'ret'].to_numpy(float), -1, 1)
    if src == 'S':   # SOL training rows = facspec's own (official SOL universe)
        FSP = '/root/aiden-bot/research/facspec/cache'
        Go = fg.load_g(); go = fg.gate(Go, 'DP20|MB50|TRAPT'); mo = Go.index[go.to_numpy()]
        Z = np.load(f'{FSP}/specX_DP20+MB50+TRAPT.npz', allow_pickle=True); assert (Z['mints'] == np.asarray(mo)).all()
        SFo = pd.read_parquet(f'{FSP}/spec_feat.parquet').set_index('mint')
        wo = [c for c in SFo.columns if c not in ('g_m3', 'g_dp20')]; assert wo == wcols, (wo, wcols)
        Xt = np.hstack([Z['A'], SFo.loc[mo, wo].to_numpy(float)]); dt_ = Go.loc[mo, 'day'].to_numpy(); yt = np.clip(Go.loc[mo, 'ret'].to_numpy(float), -1, 1)
    else:
        Xt, dt_, yt = Xm, dm, ym
    has = np.isfinite(yt); out = []; info = []
    for D in DAYS:
        last = (pd.Timestamp(D) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        tr = np.nonzero((dt_ < last) & has)[0]
        info.append(dict(tday=D, train_rows=len(tr)))
        if len(tr) < 500: continue
        m = lgb.train({**PRM, 'seed': seed}, lgb.Dataset(Xt[tr], yt[tr], feature_name=fs + wcols), num_boost_round=300)
        for w, dd in (('D', D), ('L', last)):
            i = np.nonzero(dm == dd)[0]
            out.append(pd.DataFrame({'mint': mine[i], 'sday': dd, 'tday': D, 'which': w, 's': m.predict(Xm[i])}))
    pd.concat(out, ignore_index=True).to_parquet(f'{C}/spec_{ser}_s{seed}.parquet', index=False)
    pd.DataFrame(info).to_csv(f'{C}/spec_info_{ser}_s{seed}.csv', index=False)
    log(f'{ser} seed {seed} done; scored gated rows {len(mine)}')

if __name__ == '__main__':
    if sys.argv[1] == 'feat': st_feat()
    else: st_train(sys.argv[2], sys.argv[3])
