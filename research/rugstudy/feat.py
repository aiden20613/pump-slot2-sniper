"""Extra causal relay features: early-wallet history inside the window (results visible only after the earlier coin's exit),
uri host; then single-feature separation: AUC rug vs non-rug in BUSY (F1 >= day q90) and PICKS (F1 top 2%), rug rate by
quintile, lift among picks. -> feat_relay.parquet, auc_relay.csv"""
import pandas as pd, numpy as np, collections, re
from sklearn.metrics import roc_auc_score
S = '/root/.hermes/cache/scratch/rugstudy'
D = pd.read_parquet(f'{S}/beh.parquet')
T = pd.read_parquet(f'{S}/trades.parquet', columns=['mint', 'rel', 'is_buy', 'user', 'sol', 't', 'slot'])
cre = D.set_index('mint')
D['vis'] = np.where(D.rug, D.ts + 2 + D.secs, D.ts + 150)  # when each coin's result is known
b01 = T[(T.rel <= 1) & (T.is_buy == 1)].merge(D[['mint', 'creator']], on='mint')
b01 = b01[b01.user != b01.creator].drop_duplicates(['mint', 'user'])
# crash sellers of rugs (wallets in the crash window), visible at the rug's exit
ty = pd.read_parquet(f'{S}/types.parquet')
order = D.sort_values('ts')[['mint', 'ts', 'vis', 'rug']].to_numpy()
w_events = collections.defaultdict(list)  # wallet -> list of (vis, rug)
for m, u in zip(b01.mint, b01.user): w_events[u].append(m)
mi = D.set_index('mint')[['ts', 'vis', 'rug']]
# per launch: for its slot 0-1 buyers, earlier launches (ts_j < ts) they bought at slot 0-1, results visible before ts+1
g = b01.groupby('mint').user.apply(list).to_dict()
ts_of = mi.ts.to_dict(); vis_of = mi.vis.to_dict(); rug_of = mi.rug.to_dict()
# creators and dumpers history: wallets that sold in a rug crash window
rows = []
for m in D.mint:
    t0 = ts_of[m]; us = g.get(m, [])
    n_prev = n_vis = n_rug = 0; wk = 0; wr = 0
    for u in us:
        ev = [x for x in w_events[u] if ts_of[x] < t0]
        if ev: wk += 1
        vv = [x for x in ev if vis_of[x] < t0 + 1]
        n_prev += len(ev); n_vis += len(vv); r = sum(1 for x in vv if rug_of[x]); n_rug += r
        if r: wr += 1
    rows.append(dict(mint=m, c_w_known=wk, c_w_known_share=wk / len(us) if us else np.nan, c_w_prev_launches=n_prev,
                     c_w_prev_rugs=n_rug, c_w_with_rug=wr, c_w_prev_rugshare=n_rug / n_vis if n_vis else np.nan))
W = pd.DataFrame(rows)
D = D.merge(W, on='mint', how='left')
D['c_uri_host'] = D.uri.str.extract(r'https?://([^/]+)/')[0].fillna('none')
D['c_uri_ipfs'] = D.uri.str.contains('/ipfs/').astype(float)
D['c_name_len'] = D.name.str.len(); D['c_sym_eq_name'] = (D.name.str.lower() == D.symbol.str.lower()).astype(float)
D['c_creator_pre_sol'] = D.x_creator_pre / 1e9
D['c_creator_left_sol'] = (D.x_creator_pre / 1e9) - D.dev_sol
D.to_parquet(f'{S}/feat_relay.parquet')
# ---------- separation
BUSY = D[D.top10]; PICK = D[D.top2]
num = [c for c in D.columns if (c.startswith('c_') or c.startswith('x_')) and D[c].dtype.kind in 'fiub' and D[c].nunique() > 1]
fp = ['s_rsr_sol', 'dev_sol', 's_buy_sol', 's_sell_sol', 'n_buyers01', 'n_buyers0', 'max_buy', 'cr_prev', 'w_known', 'w_mean', 'cp_n_1h', 'cp_crash_1h', 'k_full_crash6h', 'k_full_n1h', 'tpl_n_1h', 'shp_n_1h', 'fp_n_signers', 'fp_tip', 'fp_cu_price', 'payer_buy', 'bw5', 'mtx_max', 'crash30', 'f1']
res = []
def auc(pop, c):
    x = pop[c]; ok = x.notna()
    if ok.sum() < 30 or pop[ok].rug.nunique() < 2: return np.nan, ok.mean()
    return roc_auc_score(pop[ok].rug, x[ok].astype(float)), ok.mean()
for c in num + fp:
    a1, cov1 = auc(BUSY, c); a2, cov2 = auc(PICK, c); a0, cov0 = auc(D, c)
    res.append(dict(feat=c, auc_all=a0, auc_busy=a1, cov_busy=cov1, auc_pick=a2, cov_pick=cov2))
A = pd.DataFrame(res)
A['sep_busy'] = (A.auc_busy - 0.5).abs(); A = A.sort_values('sep_busy', ascending=False)
A.to_csv(f'{S}/auc_relay.csv', index=False)
pd.set_option('display.width', 200)
print(A.head(45).round(3).to_string())
print('busy', len(BUSY), BUSY.rug.mean().round(3), 'picks', len(PICK), PICK.rug.mean().round(3))
for col in ('c_uri_host', 'x_tool', 'c_top_outer', 'x_ix0', 'x_xfer_dests'):
    t = BUSY.groupby(col).rug.agg(['size', 'mean']).sort_values('size', ascending=False).head(10)
    print(col); print(t.round(3).to_string())
