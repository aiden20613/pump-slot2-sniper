"""Refined rug types (hindsight): who sold in the trigger slot (the slot whose end price is <= -20% from entry) and the 3 slots before,
coordination = sellers in ONE slot. -> types2.parquet, types2.txt"""
import pandas as pd, numpy as np
pd.set_option('display.width', 250)
S = '/root/.hermes/cache/scratch/rugstudy'
D = pd.read_parquet(f'{S}/feat_relay2.parquet'); R = D[D.rug].copy()
T = pd.read_parquet(f'{S}/trades.parquet'); T = T[T.mint.isin(set(R.mint))]
T['px'] = T.vsr.astype(float) / T.vtr.astype(float)
rows = []
for m, g in T.groupby('mint'):
    r = R.set_index('mint').loc[m]; cr = r.creator
    g = g.sort_values(['slot', 'recv_us', 'ei']); roles = {}
    for u, ib, rel in zip(g.user, g.is_buy, g.rel):
        if u not in roles: roles[u] = 'dev' if u == cr else ('unb' if not ib else ('s01' if rel <= 1 else 'late'))
    g = g.assign(role=g.user.map(roles))
    if r.h_stop_rel != r.h_stop_rel: continue
    cs = int(r.cslot) + int(r.h_stop_rel)
    trig = g[(g.slot == cs) & (g.is_buy == 0)]; win = g[(g.slot >= cs - 3) & (g.slot <= cs) & (g.is_buy == 0)]
    tot = win.sol.sum()
    d = dict(mint=m, trig_share=trig.sol.sum() / tot if tot else np.nan, trig_n_sellers=trig.user.nunique(),
             trig_n_roles=trig[trig.role != 'late'].role.nunique(), trig_crew_sellers=trig[trig.role.isin(['dev', 's01', 'unb'])].user.nunique())
    for ro in ('dev', 's01', 'unb', 'late'): d[f'trig_{ro}'] = trig[trig.role == ro].sol.sum() / max(trig.sol.sum(), 1e-9)
    # how many of the slot 0-1 buyer wallets sold within 1 slot of the trigger
    s01w = {u for u, ro in roles.items() if ro == 's01'}
    d['s01_sold_at_trig'] = trig[trig.role == 's01'].user.nunique() / max(len(s01w), 1)
    rows.append(d)
X = R.merge(pd.DataFrame(rows), on='mint', how='left')
def typ(r):
    crew = (r.h_crash_share_creator or 0) + (r.h_crash_share_b01 or 0) + (r.h_crash_share_unbought or 0)
    coord = (r.trig_crew_sellers >= 3) and (r.trig_share >= 0.6)
    u = r.h_crash_share_unbought or 0; dv = r.h_crash_share_creator or 0; b = r.h_crash_share_b01 or 0
    if coord and crew >= 0.7 and u >= 0.3: return 'F1 factory dump via transfer wallets'
    if coord and crew >= 0.7: return 'F2 factory dump by slot0-1 wallets'
    if dv >= 0.5: return 'D dev dump'
    if b >= 0.5: return 'S early-buyer exit (not coordinated)'
    if u >= 0.5: return 'U transfer-wallet exit (not coordinated)'
    return 'O other / late-buyer selling'
X['type2'] = X.apply(typ, axis=1)
X['bait'] = X.h_peak_before_stop_x >= 1.15
X['half'] = np.where(X.ts < 1795737600, 'A', 'B')
X[['mint', 'type2', 'bait', 'half', 'trig_share', 'trig_n_sellers', 'trig_crew_sellers', 'trig_n_roles', 's01_sold_at_trig', 'trig_dev', 'trig_s01', 'trig_unb', 'trig_late']].to_parquet(f'{S}/types2.parquet')
out = []
tab = X.groupby('type2').agg(rugs=('mint', 'size'), A_12h=('half', lambda s: (s == 'A').sum()), B_12h=('half', lambda s: (s == 'B').sum()),
                             busy=('top10', 'sum'), picks=('top2', 'sum'), live_buys=('live_n', 'sum'), live_sol=('live_net', 'sum'),
                             t_stop=('h_t_stop', 'median'), trig_sellers=('trig_n_sellers', 'median'), dev_buy=('dev_sol', 'median'),
                             sol_in_curve=('s_rsr_sol', 'median'), buyers01=('n_buyers01', 'median'), unb_sellers=('h_n_unbought_sellers', 'median'),
                             bait=('bait', 'mean'), end_x=('h_stop_slot_end_x', 'median'), multi_tx=('c_multi_te_share', 'median'),
                             no_cb=('c_ata_first_share', 'median'), no_tipxfer=('c_no_xfer_create', 'mean'), cr_left=('c_creator_left_sol', 'median'))
tab['share_rugs'] = tab.rugs / tab.rugs.sum(); tab['share_live_rug_buys'] = tab.live_buys / tab.live_buys.sum()
out.append(tab.round(2).T.to_string())
out.append(pd.crosstab(X.type2, pd.cut(X.h_t_stop, [-1, 2, 10, 30, 121])).to_string())
open(f'{S}/types2.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
