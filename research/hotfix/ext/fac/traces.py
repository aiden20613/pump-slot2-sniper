"""Relay-only slot-1 traces for every launch (rug-study definitions: beh.py, feat.py, sep_relay.py, final_eval.py).
Inputs: S/x/tr_*.parquet (rel <= 1 TradeEvents), S/x/cx_*.parquet (full create tx facts), pipeline launch tables.
Output: S/traces.parquet (one row per first-seen mint) with
  packed : c_multi_te_share, c_max_te_tx, c_n_wallets_shared_tx, c_buys_per_wallet01, c_n_buy_tx01, pk_rugsh6h
  tipfee : c_fee_sol, x_n_xfers, c_no_xfer_create, x_jito_tip, x_cu_price, x_cu_limit, nt_rugsh6h
  wallet : c_w_prev_rugshare, c_w_with_rug, c_w_known_share, c_w_prev_rugs, c_w_prev_launches   (full history from 9 Oct)
  amtcu  : c_b01_round, x_cu, c_ata_first_share, c_cb_first_share, c_b01_top_share, c_b01_med, c_b01_n_ge1,
           c_creator_left_sol, c_creator_pre_sol, x_n_keys, x_alt
  + study-window versions of the wallet group (memory only from WIN0) for the parity check: cw_*
Rug = ret < -0.4 on a non-gap launch, visible at ts + 2 + secs; other results visible at ts + 150 (as rugwave/build.py).
pk_rugsh6h / nt_rugsh6h: rug share of results visible in the last 6 h (at ts + 1) among earlier launches with
c_multi_te_share >= 0.5 / with no transfer in the create tx (n >= 20 else NaN): regime-aware memories of the two tools.
"""
import glob, json, sys, heapq, collections, time
import numpy as np, pandas as pd
sys.path.insert(0, "/root/aiden-bot/research/hotfix/ext/fac"); from facenv import CACHE, LFILES  # noqa: E402
S = CACHE
ATA = 'ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL'; CB = 'ComputeBudget111111111111111111111111111111'; SYS = '11111111111111111111111111111111'
WIN0 = 1795694400  # 26 Nov 12:00 UTC (study window start)
t0 = time.time()
def log(m): print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint'])
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'creator', 'dev_sol', 'ret', 'secs', 'gap', 'day'])
               for f in LFILES], ignore_index=True).drop_duplicates('mint', keep='first')
L = L.merge(T, on='mint', validate='1:1').sort_values('mid').reset_index(drop=True)
assert (L.mid.to_numpy() == np.arange(len(L))).all()
log(f'launches {len(L)}')
# ---------------- trades rel <= 1
TR = pd.concat([d for d in (pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/x/tr_*.parquet'))) if len(d)], ignore_index=True)
TR['mid'] = TR.mid.astype(np.int64)
TR = TR.drop_duplicates(['sig', 'ei'])
log(f'trades rel<=1 {len(TR)} for {TR.mid.nunique()} launches')
cr = L.creator.to_numpy(object)
TR['cr'] = cr[TR.mid.to_numpy()]
B = TR[(TR.is_buy == 1) & (TR.user != TR.cr)].copy()
g = B.groupby('mid')
per = B.groupby(['mid', 'user']).sol.sum().reset_index()
pg = per.groupby('mid').sol
F = pd.DataFrame(index=pd.Index(np.arange(len(L)), name='mid'))
F['c_n_b01'] = g.user.nunique()
F['c_b01_top_share'] = pg.max() / pg.sum()
F['c_b01_med'] = pg.median()
F['c_b01_n_ge1'] = per[per.sol >= 1].groupby('mid').size()
F.loc[F.c_n_b01.notna() & F.c_b01_n_ge1.isna(), 'c_b01_n_ge1'] = 0
B['rnd'] = ((B.sol * 100).round(6) % 1 == 0).astype(float)
F['c_b01_round'] = B.groupby('mid').rnd.mean()
B['msol'] = np.where(B.n_te >= 2, B.sol, 0.0)
gg = B.groupby('mid'); F['c_multi_te_share'] = gg.msol.sum() / gg.sol.sum().clip(lower=1e-12)
F.loc[(B.groupby('mid').sol.sum().reindex(F.index).fillna(0) <= 0).to_numpy(), 'c_multi_te_share'] = np.nan
F['c_n_buy_tx01'] = g.sig.nunique()
F['c_buys_per_wallet01'] = g.size() / g.user.nunique()
for c, p in (('c_ata_first_share', ATA), ('c_cb_first_share', CB), ('c_sys_first_share', SYS)):
    B['_o'] = (B.outer == p).astype(float); F[c] = B.groupby('mid')._o.mean()
F['c_max_te_tx'] = g.n_te.max()
F['c_n_wallets_shared_tx'] = B.groupby(['mid', 'sig']).user.nunique().groupby('mid').max()
log('trade traces done')
# ---------------- create tx
CX = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/x/cx_*.parquet'))], ignore_index=True)
CX = CX.drop_duplicates('mint', keep='first').merge(T, on='mint')
log(f'create txs {len(CX)} matched to launches')
crm = dict(zip(L.mint, L.creator))
pre = []; nb = []; nbu = []; so = []
for m, bal, ib in zip(CX.mint, CX.bal, CX.inner_buys):
    c = crm[m]; b = json.loads(bal); x = b.get(c); pre.append(x[0] if x else np.nan)
    ib = json.loads(ib); nb.append(len(ib)); nbu.append(len({u for u, s, isb in ib if isb})); so.append(sum(s for u, s, isb in ib if isb and u != c))
CX['x_creator_pre'] = pre; CX['x_n_buys_create'] = nb; CX['x_buyers_create'] = nbu; CX['x_sol_create_others'] = so
CXm = CX.set_index('mid')
F['has_ctx'] = CXm.reindex(F.index).mint.notna().astype(float)
F['c_fee_sol'] = CXm.fee / 1e9
F['x_n_xfers'] = CXm.n_xfers
F['c_no_xfer_create'] = (CXm.n_xfers == 0).astype(float)
F.loc[F.has_ctx == 0, 'c_no_xfer_create'] = np.nan
F['x_jito_tip'] = CXm.tips; F['x_cu_price'] = CXm.cu_price; F['x_cu_limit'] = CXm.cu_limit; F['x_cu'] = CXm.cu
F['x_n_keys'] = CXm.n_keys; F['x_alt'] = CXm.alt_n; F['x_holders_after'] = CXm.holders_after; F['x_n_signers'] = CXm.n_signers
F['x_n_buys_create'] = CXm.x_n_buys_create; F['x_buyers_create'] = CXm.x_buyers_create; F['x_sol_create_others'] = CXm.x_sol_create_others
F['c_creator_pre_sol'] = CXm.x_creator_pre / 1e9
F['c_creator_left_sol'] = F.c_creator_pre_sol - L.dev_sol.to_numpy()
log('create traces done')
# ---------------- early-wallet history (causal: earlier launches ts_j < ts, results visible before ts + 1)
ts = L.ts.to_numpy(np.int64); ret = L.ret.to_numpy(float); secs = L.secs.fillna(0).to_numpy(float); gap = L.gap.fillna(False).to_numpy(bool)
isrug = (ret < -0.4) & ~gap & ~np.isnan(ret)
vis = np.where(gap | np.isnan(ret), np.inf, np.where(isrug, ts + 2 + secs, ts + 150.0))
# study-window version: rug = ret < -0.4 (gap not excluded), vis = ts+2+secs if rug else ts+150
srug = ret < -0.4; svis = np.where(srug, ts + 2 + L.secs.to_numpy(float), ts + 150.0)
W01 = B.drop_duplicates(['mid', 'user'])[['mid', 'user']]
wl = W01.groupby('mid').user.apply(list).to_dict()
def wallet_hist(vis, rug, start=None):
    order = np.argsort(ts, kind='stable'); n = len(L)
    out = {k: np.full(n, np.nan) for k in ('known', 'known_share', 'prev', 'rugs', 'with_rug', 'rugshare')}
    nprev = collections.Counter(); nvis = collections.Counter(); nrug = collections.Counter()
    pend = []; addq = []  # addq: launches not yet added to 'prev' (added once ts_j < current ts)
    i = 0
    while i < n:
        j = i; tcur = ts[order[i]]
        while j < n and ts[order[j]] == tcur: j += 1
        # add earlier launches (ts < tcur) to prev counts and pending reveals
        for k in addq:
            for u in wl.get(k, ()):
                nprev[u] += 1
                if np.isfinite(vis[k]): heapq.heappush(pend, (vis[k], k, u))
        addq = []
        while pend and pend[0][0] < tcur + 1:
            v, k, u = heapq.heappop(pend); nvis[u] += 1
            if rug[k]: nrug[u] += 1
        for q in range(i, j):
            k = order[q]
            us = wl.get(k, [])
            if start is None or ts[k] >= start:
                wk = sum(1 for u in us if nprev[u] > 0); nv = sum(nvis[u] for u in us); nr = sum(nrug[u] for u in us)
                out['known'][k] = wk; out['known_share'][k] = wk / len(us) if us else np.nan
                out['prev'][k] = sum(nprev[u] for u in us); out['rugs'][k] = nr
                out['with_rug'][k] = sum(1 for u in us if nrug[u] > 0); out['rugshare'][k] = nr / nv if nv else np.nan
            if start is None or ts[k] >= start: addq.append(k)
        i = j
    return out
H = wallet_hist(vis, isrug)
for a, b in (('known', 'c_w_known'), ('known_share', 'c_w_known_share'), ('prev', 'c_w_prev_launches'), ('rugs', 'c_w_prev_rugs'),
             ('with_rug', 'c_w_with_rug'), ('rugshare', 'c_w_prev_rugshare')):
    F[b] = H[a]
log('wallet history (full) done')
H = wallet_hist(svis, srug, start=WIN0)
for a, b in (('known', 'cw_known'), ('prev', 'cw_prev'), ('rugs', 'cw_rugs'), ('with_rug', 'cw_with_rug'), ('rugshare', 'cw_rugshare')):
    F[b] = H[a]
log('wallet history (window) done')
# ---------------- regime memories: rug share among recent launches with the tool
def tool_mem(flag, w=21600, nmin=20):
    order = np.argsort(ts, kind='stable'); n = len(L); out = np.full(n, np.nan)
    ev = sorted((vis[k], k) for k in range(n) if flag[k] and np.isfinite(vis[k]))  # results by visible time
    vt = np.array([e[0] for e in ev]); vr = np.array([isrug[e[1]] for e in ev], float); cr_ = np.concatenate([[0], np.cumsum(vr)])
    for k in range(n):
        td = ts[k] + 1; hi = np.searchsorted(vt, td, 'left'); lo = np.searchsorted(vt, td - w, 'left')
        if hi - lo >= nmin: out[k] = (cr_[hi] - cr_[lo]) / (hi - lo)
    return out
F['pk_rugsh6h'] = tool_mem((F.c_multi_te_share.to_numpy() >= 0.5))
F['nt_rugsh6h'] = tool_mem((F.c_no_xfer_create.to_numpy() == 1))
log('tool memories done')
F = F.reset_index().merge(L[['mid', 'mint', 'day', 'ts']], on='mid')
F.to_parquet(f'{S}/traces.parquet')
log(f'wrote {F.shape}; coverage trades {F.c_n_b01.notna().mean():.3f}, ctx {F.has_ctx.mean():.3f}')
print(F.groupby('day')[['has_ctx']].mean().T.round(3).to_string())
