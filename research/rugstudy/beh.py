"""Relay-only behaviour + causal features for ALL window launches.
-> scratch/rugstudy/beh.parquet (one row per mint)
Causal (slot <= 1, i.e. known at our decision): prefix c_.  Hindsight behaviour (after our buy): prefix h_."""
import json, glob, collections, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/rugstudy'
C = pd.read_parquet(f'{S}/coins.parquet')
T = pd.read_parquet(f'{S}/trades.parquet')
T['px'] = T.vsr.astype(float) / T.vtr.astype(float)
# ---- full create tx facts
ctx = {}
for f in glob.glob(f'{S}/rx/ctx_*.jsonl'):
    for l in open(f):
        j = json.loads(l)
        if j.get('mint'): ctx.setdefault(j['mint'], j)
cre = C.set_index('mint')
rows = []
# outer program popularity for naming
for m, g in T.groupby('mint', sort=False):
    r = cre.loc[m]; cr = r.creator; t0 = r.ts
    g = g.sort_values(['slot', 'recv_us', 'ei'])
    e = g[g.rel <= 1]; b = e[e.is_buy == 1]; bo = b[b.user != cr]
    d = dict(mint=m)
    d['c_n_trades01'] = len(e); d['c_n_sells01'] = int((e.is_buy == 0).sum())
    d['c_buy_sol_others01'] = bo.sol.sum(); d['c_n_b01'] = bo.user.nunique()
    d['c_n_b0'] = bo[bo.rel <= 0].user.nunique(); d['c_sol_b0'] = bo[bo.rel <= 0].sol.sum()
    d['c_sol_s1_share'] = bo[bo.rel == 1].sol.sum() / max(bo.sol.sum(), 1e-9)
    if len(bo):
        per = bo.groupby('user').sol.sum()
        d['c_b01_cv'] = per.std() / per.mean() if len(per) > 1 else np.nan
        d['c_b01_top_share'] = per.max() / per.sum()
        d['c_b01_med'] = per.median()
        d['c_b01_n_ge1'] = int((per >= 1).sum())
        d['c_b01_equal'] = per.round(2).value_counts().iloc[0] / len(per) if len(per) > 2 else np.nan
        d['c_b01_round'] = float(((bo.sol * 100).round(6) % 1 == 0).mean())  # exact 0.01-SOL amounts (spent SOL incl fee? approx)
        d['c_multi_te_share'] = bo[bo.n_te >= 2].sol.sum() / bo.sol.sum()
        oc = bo.outer.fillna('?').value_counts()
        d['c_outer_direct_share'] = float((bo.outer == '6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P').mean())
        d['c_n_outer'] = len(oc); d['c_top_outer'] = oc.index[0]; d['c_top_outer_share'] = oc.iloc[0] / len(bo)
        d['c_n_buy_tx01'] = bo.sig.nunique()
        d['c_buys_per_wallet01'] = len(bo) / bo.user.nunique()
    d['c_dev_sol'] = b[b.user == cr].sol.sum()
    d['c_creator_sold01'] = int(((e.is_buy == 0) & (e.user == cr)).any())
    # ---- entry and price path
    pre = g[g.rel <= 2]
    if not len(pre):
        rows.append(d); continue
    pe = pre.px.iloc[-1]; d['entry_px'] = pe
    post = g[(g.rel > 2) & (g.t <= 120)]
    roles = {}
    for u, ib, rel in zip(g.user, g.is_buy, g.rel):
        if u in roles: continue
        roles[u] = 'creator' if u == cr else ('unbought' if not ib else ('b01' if rel <= 1 else ('b2' if rel == 2 else 'late')))
    g = g.assign(role=g.user.map(roles))
    if len(post):
        x = post.px.to_numpy() / pe
        d['h_peak_x'] = x.max(); d['h_t_peak'] = post.t.iloc[int(x.argmax())]
        k = np.nonzero(x <= 0.8)[0]
        if len(k):
            i = k[0]; cslot = post.slot.iloc[i]; d['h_t_stop'] = post.t.iloc[i]; d['h_stop_rel'] = int(post.rel.iloc[i])
            # price at end of the trigger slot
            ins = post[post.slot == cslot]; d['h_stop_slot_end_x'] = ins.px.iloc[-1] / pe
            before = post[post.slot < cslot]; d['h_pre_stop_x'] = (before.px.iloc[-1] / pe) if len(before) else 1.0
            d['h_peak_before_stop_x'] = (before.px.max() / pe) if len(before) else 1.0
            win = g[(g.slot >= cslot - 3) & (g.slot <= cslot) & (g.is_buy == 0)]
            tot = win.sol.sum(); d['h_crash_sell_sol'] = tot; d['h_crash_n_sellers'] = win.user.nunique()
            for ro in ('creator', 'b01', 'b2', 'late', 'unbought'):
                d[f'h_crash_share_{ro}'] = win[win.role == ro].sol.sum() / tot if tot > 0 else np.nan
            if tot > 0:
                ps = win.groupby('user').sol.sum(); d['h_crash_top_seller_share'] = ps.max() / tot
            d['h_crash_slot_n_sells'] = int(((g.slot == cslot) & (g.is_buy == 0)).sum())
            d['h_crash_slot_span'] = int(cslot - (before.slot.iloc[-1] if len(before) else cslot))
    s120 = g[(g.t <= 120) & (g.is_buy == 0)]; tot = s120.sol.sum(); d['h_sell_sol_120'] = tot
    for ro in ('creator', 'b01', 'b2', 'late', 'unbought'):
        d[f'h_sell_share_{ro}'] = s120[s120.role == ro].sol.sum() / tot if tot > 0 else np.nan
    cs = g[(g.user == cr) & (g.is_buy == 0)]
    d['h_creator_first_sell_t'] = cs.t.iloc[0] if len(cs) else np.nan
    d['h_creator_sell_sol'] = cs.sol.sum()
    d['h_n_unbought_sellers'] = g[(g.role == 'unbought') & (g.t <= 120)].user.nunique()
    ub = g[(g.role == 'unbought') & (g.is_buy == 0)]
    d['h_unbought_first_t'] = ub.t.iloc[0] if len(ub) else np.nan
    bw = set(bo.user)
    if bw:
        sb = g[(g.user.isin(bw)) & (g.is_buy == 0)].groupby('user').t.min()
        d['h_b01_sold_share_10s'] = float((sb <= 10).sum() / len(bw)); d['h_b01_sold_share_120'] = float((sb <= 120).sum() / len(bw))
        d['h_b01_first_sell_t'] = sb.min() if len(sb) else np.nan
    late = g[(g.role == 'late') & (g.is_buy == 1) & (g.t <= 120)]
    d['h_late_buy_sol'] = late.sol.sum(); d['h_late_n_buyers'] = late.user.nunique()
    rows.append(d)
B = pd.DataFrame(rows)
# create-tx features
cf = []
for m in C.mint:
    j = ctx.get(m)
    if j is None: cf.append(dict(mint=m)); continue
    cr = cre.loc[m].creator
    bal = j.get('bal') or {}
    ib = j.get('inner_buys') or []
    cf.append(dict(mint=m, x_n_signers=len(j['signers']), x_n_keys=j['n_keys'], x_alt=j['alt_n'], x_tool=j.get('tool'), x_cu_limit=j.get('cu_limit'),
                   x_cu_price=j.get('cu_price'), x_jito_tip=sum(j.get('tips') or []), x_n_xfers=len(j.get('xfers') or []),
                   x_xfer_dests=';'.join(sorted({d_ for d_, a in (j.get('xfers') or []) if a and a < 50_000_000})),
                   x_n_buys_create=len(ib), x_buyers_create=len({u for u, s, isb in ib if isb}),
                   x_sol_create_others=sum(s for u, s, isb in ib if isb and u != cr), x_payer_is_creator=int(j['payer'] == cr),
                   x_creator_pre=(bal.get(cr) or [None])[0], x_payer_pre=j.get('payer_pre'), x_payer_post=j.get('payer_post'),
                   x_fee=j.get('fee'), x_cu=j.get('cu'), x_holders_after=j.get('holders_after'), x_version=str(j.get('version')),
                   x_ix0=(j.get('ixn') or [''])[0], x_mayhem=int(any('Mayhem' in s for s in j.get('ixn') or [])), x_late=int(j.get('late')),
                   x_recv_lag_ms=(j['recv_us'] - cre.loc[m].c_recv_us) / 1000 if j.get('recv_us') and cre.loc[m].c_recv_us == cre.loc[m].c_recv_us else np.nan))
X = pd.DataFrame(cf)
D = C.merge(B, on='mint', how='left').merge(X, on='mint', how='left')
D.to_parquet(f'{S}/beh.parquet')
print(len(D), 'with trades', B.mint.nunique(), 'ctx', X.x_n_signers.notna().sum())
print(D[D.rug][['h_peak_before_stop_x', 'h_pre_stop_x', 'h_stop_slot_end_x', 'h_t_stop', 'h_crash_share_creator', 'h_crash_share_b01', 'h_crash_share_unbought', 'h_crash_share_late']].describe().round(3))
