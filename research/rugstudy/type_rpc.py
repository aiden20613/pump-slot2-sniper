"""RPC facts per rug type vs non-rug controls (weighted to population)."""
import pandas as pd, numpy as np, sys
sys.path.insert(0, '/root/aiden-bot/research/rugstudy'); import ev
pd.set_option('display.width', 250)
S = '/root/.hermes/cache/scratch/rugstudy'
F = pd.read_parquet(f'{S}/rpc_feats.parquet'); ty = pd.read_parquet(f'{S}/types_final.parquet')
D = ev.weights(ev.base().merge(F, on='mint', how='left').merge(ty, on='mint', how='left'))
D = D[D.w.notna()]
D.loc[~D.rug & D.busy8, 'type2'] = 'busy8 non-rug'
P = D[~D.rug & D.top2].assign(type2='pick non-rug')
X = pd.concat([D[D.type2.notna()], P])
def wm(g, c, f=lambda s: s):
    v = g[c]; ok = v.notna()
    return np.average(f(v[ok]), weights=g.w[ok]) if ok.sum() else np.nan
rows = []
for t, g in X.groupby('type2'):
    rows.append(dict(type=t, n=len(g), creator_fresh=wm(g, 'k_prior_n', lambda s: s <= 2), funded_5s=wm(g, 'k_fund_gap_s', lambda s: s <= 5),
                     fund_sol_med=g.k_fund_sol.median(), funder_prev_creator=wm(g, 'k_funder_prev_creator'), funder_prev_rug=wm(g, 'k_funder_prev_rug_creator'),
                     buyers_fresh=wm(g, 'b_fresh_share'), buyers_veteran=wm(g, 'b_veteran_share'), buyers_funded60=wm(g, 'b_funded_60s_share'),
                     fanout_s1=wm(g, 'm_xfer_rcpt_s1', lambda s: s >= 10), fanout_s2=wm(g, 'm_xfer_rcpt_s2', lambda s: s >= 10),
                     u_found=wm(g, 'u_found', lambda s: s > 0), u_from_dev=wm(g, 'u_from_dev', lambda s: s > 0), u_xfer_to_sell=g.u_xfer_to_sell_s.median(),
                     u_xfer_rel=g.u_xfer_rel_min.median()))
print(pd.DataFrame(rows).set_index('type').round(2).T.to_string())
