import pandas as pd, numpy as np
pd.set_option('display.width', 250)
S = '/root/.hermes/cache/scratch/rugstudy'
D = pd.read_parquet(f'{S}/feat_relay2.parquet'); t2 = pd.read_parquet(f'{S}/types2.parquet')
D = D.merge(t2[['mint', 'type2']], on='mint', how='left')
D['type2'] = D.type2.replace({'U transfer-wallet exit (not coordinated)': 'F1 factory dump via transfer wallets'})
D.loc[~D.rug & (D.s_rsr_sol >= 8), 'type2'] = 'zz busy8 NON-rug'
D.loc[~D.rug & D.top2, 'type2'] = 'zz pick NON-rug'
g = D[D.type2.notna()].groupby('type2')
t = pd.DataFrame({'n': g.size(), 'F1_med': g.f1.median(), 'in_picks': g.top2.sum(), 'sol_curve_s1': g.s_rsr_sol.median(), 'buyers01': g.n_buyers01.median(),
                  'dev_buy': g.dev_sol.median(), 'creator_left': g.c_creator_left_sol.median(), 'multi_buy_tx': g.c_multi_te_share.median(),
                  'no_cb_buys': g.c_ata_first_share.median(), 'no_tip_xfer_create': g.c_no_xfer_create.mean(), 'round_buys': g.c_b01_round.median(),
                  'top_buyer_share': g.c_b01_top_share.median(), 'early_w_prev_rugsh': g.c_w_prev_rugshare.median(), 'copies_1h': g.cp_n_1h.median(),
                  'ret_mean': g.ret.mean()})
print(t.round(2).T.to_string())
D[['mint', 'type2']].to_parquet(f'{S}/types_final.parquet')
