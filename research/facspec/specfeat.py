"""WAVE inputs for the FACTORY SPECIALIST, strictly point-in-time (decision = end of slot 1, only launches with ts' < ts count;
a copy's result counts only once KNOWN: known_t = ts' + 2 + secs' if it exited by TP/SL (secs < 120) else ts' + 150; need known_t < ts).
Rows: every launch flagged by gate M3 (DP20|MB50|TRAPT) or DP20 (the two gates tested), 9 Oct - 4 Dec 13:34 UTC.
Wave keys (earlier launches, 6 h): N = same folded name, D = exact creator buy (dev_sol rounded 1e-4, >= 0.01),
W = >= 2 shared rare (<= 20 early buys/h) slot 0-1 buyers (1 h, = facgate ovr1h links).
Per key: n10/n30/n60 min, n6h (copy index - 1), minutes since first copy in 6 h, gap to previous copy (s),
known results of previous copies: n known, last1, mean last3, mean last5, share TP (ret >= 0.28), share rug (ret < -0.4),
secs-to-TP of last pumped copy, age of last known result, TP/no-TP switches in last 4 known (alternation).
Spend: creator buy (V1F dev_sol), bait wallet Bgcrbz4 SOL, trap-wallet buyers (n, SOL), mb_sol_share (V1F), fresh wallets
(no earlier early buy since 23 Oct): n fresh / n seen-before, biggest fresh buy, fresh SOL.
Regime: gated coins whose result became known in the last 30/60 min: n, share TP, share rug, mean ret.
-> cache/spec_feat.parquet (mint + inputs)"""
import glob, sys, time, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import load_g, gate
T = '/root/aiden-bot/research/traps/cache'; O = '/root/aiden-bot/research/facspec/cache'
BAIT = 'Bgcrbz4BvTdajCbRgAKbwVU4hQcHPYy9Nk5rL9xpA8eu'
t00 = time.time()
def log(m): print(f'[{time.time()-t00:5.0f}s] {m}', flush=True)
G = load_g()
gm = gate(G, 'DP20|MB50|TRAPT') | gate(G, 'DP20')
ts = G.ts.to_numpy(np.int64); ret = G.ret.to_numpy(float); secs = G.secs.to_numpy(float)
known = np.where(np.isfinite(secs) & (secs < 120), ts + 2 + np.nan_to_num(secs), ts + 150).astype(np.int64)
known = np.where(np.isfinite(ret), known, np.int64(1 << 40))
tp = ret >= 0.28; rug = ret < -0.4
tgt = np.nonzero(gm.to_numpy())[0]
log(f'launches {len(G)}  target rows (M3|DP20) {len(tgt)}')
F = pd.DataFrame(index=G.index[tgt])
S = np.int64(1 << 32); B0 = 1_780_000_000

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

# early-wallet group links (rare wallets, 1 h, >= 2 shared) -> outcomes of linked earlier launches
E = pd.concat([pd.read_parquet(f, columns=['mint', 'wallet', 't0', 'rel', 'early_sol']) for f in sorted(glob.glob(f'{T}/early/*.parquet'))], ignore_index=True)
E = E[E.mint.isin(G.index)].drop_duplicates(['mint', 'wallet'])
E['ts'] = E.mint.map(G.ts).astype(np.int64)
wid, _ = pd.factorize(E.wallet); E['w'] = wid.astype(np.int64)
E = E.sort_values(['ts'], kind='stable')
kw = E.w.to_numpy() * S + (E.ts.to_numpy() - B0); s_ = np.sort(kw)
E['wn1h'] = np.searchsorted(s_, kw, 'left') - np.searchsorted(s_, kw - 3600, 'left')
E['prior'] = np.searchsorted(s_, kw, 'left') - np.searchsorted(s_, E.w.to_numpy() * S, 'left')   # earlier early buys by wallet
log(f'early rows {len(E)}')
tset = set(F.index)
ET = E[E.mint.isin(tset)]
# spend
F['bait_sol'] = ET[ET.wallet == BAIT].groupby('mint').early_sol.sum().reindex(F.index).fillna(0)
P = pd.read_parquet(f'{T}/pit.parquet', columns=['mint', 'wallet', 'n_past', 'm_ret', 'early_sol'])
P = P[P.mint.isin(tset)]; tr = P[(P.n_past >= 10) & (P.m_ret <= -0.4)]
F['trap_n'] = tr.groupby('mint').size().reindex(F.index).fillna(0); F['trap_sol'] = tr.groupby('mint').early_sol.sum().reindex(F.index).fillna(0)
fr = ET[ET.prior == 0]; kn_ = ET[ET.prior > 0]
F['fresh_n'] = fr.groupby('mint').size().reindex(F.index).fillna(0); F['seen_n'] = kn_.groupby('mint').size().reindex(F.index).fillna(0)
F['fresh_max'] = fr.groupby('mint').early_sol.max().reindex(F.index).fillna(0); F['fresh_sol'] = fr.groupby('mint').early_sol.sum().reindex(F.index).fillna(0)
F['has_early'] = F.index.isin(ET.mint.unique()).astype(float)
# wallet links
EE = E[E.wn1h <= 20][['mint', 'w', 'ts']]
cur = EE[EE.mint.isin(tset)]
L = []
for d in sorted(pd.to_datetime(cur.ts, unit='s').dt.strftime('%Y-%m-%d').unique()):
    t1 = pd.Timestamp(d).value // 10**9
    c = cur[(cur.ts >= t1) & (cur.ts < t1 + 86400)]
    pv = EE[(EE.ts >= t1 - 3600) & (EE.ts < t1 + 86400)]
    J = c.merge(pv, on='w', suffixes=('', '_j'))
    J = J[(J.ts_j < J.ts) & (J.ts_j >= J.ts - 3600)]
    n = J.groupby(['mint', 'mint_j']).size()
    L.append(n[n >= 2].reset_index()[['mint', 'mint_j']])
L = pd.concat(L, ignore_index=True)
pos = pd.Series(np.arange(len(G)), index=G.index)
L['i'] = L.mint.map(pos); L['j'] = L.mint_j.map(pos)
L['kn'] = known[L.j] < ts[L.i]; L['r'] = np.clip(ret[L.j], -1, 1); L['tp'] = tp[L.j]; L['rug'] = rug[L.j]; L['tj'] = ts[L.j]
F['ww_n'] = L.groupby('mint').size().reindex(F.index).fillna(0)
K = L[L.kn].sort_values('tj')
g = K.groupby('mint')
F['ww_nknown'] = g.size().reindex(F.index).fillna(0); F['ww_mean'] = g.r.mean().reindex(F.index)
F['ww_last1'] = g.r.last().reindex(F.index); F['ww_tpsh'] = g.tp.mean().reindex(F.index); F['ww_rugsh'] = g.rug.mean().reindex(F.index)
log(f'wallet links {len(L)}')
# regime: gated (M3) coins with results that became known in the last 30/60 min
g3 = gate(G, 'DP20|MB50|TRAPT').to_numpy() & np.isfinite(ret)
gi = np.nonzero(g3)[0]; o = np.argsort(known[gi], kind='stable'); gi = gi[o]; kt = known[gi]
cs = lambda x: np.concatenate([[0.0], np.cumsum(x)])
Cn = cs(np.ones(len(gi))); Ct = cs(tp[gi]); Cr = cs(rug[gi]); Cm = cs(np.clip(ret[gi], -1, 1))
for w in (30, 60):
    hi = np.searchsorted(kt, ts[tgt], 'left'); lo = np.searchsorted(kt, ts[tgt] - 60 * w, 'left')
    n = Cn[hi] - Cn[lo]
    with np.errstate(invalid='ignore', divide='ignore'):
        F[f'rg{w}_n'] = n; F[f'rg{w}_tpsh'] = np.where(n > 0, (Ct[hi] - Ct[lo]) / n, np.nan)
        F[f'rg{w}_rugsh'] = np.where(n > 0, (Cr[hi] - Cr[lo]) / n, np.nan); F[f'rg{w}_mean'] = np.where(n > 0, (Cm[hi] - Cm[lo]) / n, np.nan)
F['g_m3'] = gate(G, 'DP20|MB50|TRAPT').to_numpy()[tgt]; F['g_dp20'] = gate(G, 'DP20').to_numpy()[tgt]
F.index.name = 'mint'; F.reset_index().to_parquet(f'{O}/spec_feat.parquet', index=False)
log(f'saved {F.shape}')
pd.set_option('display.width', 200); print(F.describe().T.round(3).to_string())
