"""Point-in-time wallet OWN-PnL history for every early buyer of every launch (step 1b).
For early-buyer row (launch L at t0, wallet w): over w's earlier early buys whose OWN result was known before t0
(known_ts < t0, sol_in > 0): n_past, mean of clip(own_ret,-1,1) (m_ret), SOL-weighted ret (w_ret = sum(out+mark)/sum(in)-1),
and same_n = w's earlier early buys (t0' < t0) of exactly the same size (rounded 1e-4 SOL), same_n24 within 24 h.
-> cache/pit.parquet ; mint-level inputs -> cache/wfeat.parquet"""
import glob, numpy as np, pandas as pd
O = '/root/aiden-bot/research/traps/cache'
E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{O}/early/*.parquet'))], ignore_index=True)
E = E.drop_duplicates(['mint', 'wallet'])
print('early rows', len(E), 'launches', E.mint.nunique(), 'wallets', E.wallet.nunique())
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
n = Cn[ix] - Cn[st]
E['n_past'] = n.astype(np.int32)
NL = 20   # recent window: the wallet's LAST 20 known results (traps switch on: Bgcrbz4 ~0% until 15 Nov, -65% after)
s2 = np.maximum(st, ix - NL); n2 = ix - s2
with np.errstate(invalid='ignore', divide='ignore'):
    E['m_all'] = np.where(n > 0, (Cr[ix] - Cr[st]) / n, np.nan)
    E['m_ret'] = np.where(n2 > 0, (Cr[ix] - Cr[s2]) / n2, np.nan)
    E['w_ret'] = np.where(n2 > 0, (Cout[ix] - Cout[s2]) / (Cin[ix] - Cin[s2]) - 1, np.nan)
    E['lose_sh'] = np.where(n2 > 0, (Clo[ix] - Clo[s2]) / n2, np.nan)
# same-size repeat buys (buy itself is public at its own t0)
sz = np.round(E.early_sol.to_numpy(float), 4)
kid, _ = pd.factorize(pd.Series(wid).astype(str) + '_' + pd.Series(sz).astype(str)); kid = kid.astype(np.int64)
k2 = kid * SH + t0; o2 = np.argsort(k2, kind='stable'); k2s = k2[o2]
st2 = np.searchsorted(k2s, kid * SH, 'left'); E['same_n'] = (np.searchsorted(k2s, k2, 'left') - st2).astype(np.int32)
E['same_n24'] = (np.searchsorted(k2s, k2, 'left') - np.searchsorted(k2s, kid * SH + t0 - 86400, 'left')).astype(np.int32)
# all-size early count in 24 h (busy-ness)
k3 = wid * SH + t0; k3s = np.sort(k3)
E['n24'] = (np.searchsorted(k3s, k3, 'left') - np.searchsorted(k3s, wid * SH + t0 - 86400, 'left')).astype(np.int32)
P = E[['mint', 'wallet', 't0', 'rel', 'early_sol', 'own_ret', 'known_ts', 'n_past', 'm_ret', 'm_all', 'w_ret', 'lose_sh', 'same_n', 'same_n24', 'n24']]
P.to_parquet(f'{O}/pit.parquet', index=False)
# mint-level B inputs (wallets with >= 5 known past early buys count as 'known')
K = P[P.n_past >= 5].copy(); sol = K.early_sol.clip(lower=0)
K['wx'] = sol * K.m_ret; K['los'] = np.where(K.m_ret <= -0.3, sol, 0.0)
g = K.groupby('mint')
W = pd.DataFrame({'tw_known': g.size(), 'tw_worst': g.m_ret.min(), 'tw_best': g.m_ret.max(),
                  'tw_wmean': g.wx.sum() / g.early_sol.sum().replace(0, np.nan),
                  'tw_ntrap': g.apply(lambda d: ((d.n_past >= 10) & (d.m_ret <= -0.4)).sum(), include_groups=False)})
tot = P.groupby('mint').early_sol.sum()
W['tw_lose_sh'] = (g.los.sum() / tot.reindex(W.index).replace(0, np.nan))
fx = P[(P.same_n24 >= 5) & (P.early_sol >= 0.01)].groupby('mint').size()
allm = pd.Index(P.mint.unique())
W = W.reindex(allm); W['tw_known'] = W.tw_known.fillna(0); W['tw_ntrap'] = W.tw_ntrap.fillna(0)
W['tw_fixed'] = fx.reindex(allm).fillna(0).to_numpy()
W.index.name = 'mint'; W.reset_index().to_parquet(f'{O}/wfeat.parquet', index=False)
print(W.describe().T.to_string())
