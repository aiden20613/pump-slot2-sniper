"""Picks (F1 top 2%, all 354 sampled -> exact) bucket tables for the top features: n, rug %, mean ret; + a few 2-feature combos."""
import pandas as pd, numpy as np
pd.set_option('display.width', 250)
S = '/root/.hermes/cache/scratch/rugstudy'
R = pd.read_parquet(f'{S}/feat_relay2.parquet')
F = pd.read_parquet(f'{S}/rpc_feats.parquet').merge(pd.read_parquet(f'{S}/failed01.parquet'), on='mint', how='left')
M = pd.read_parquet(f'{S}/meta_feats.parquet')
D = R.merge(F, on='mint', how='left', suffixes=('', '_r')).merge(M, on='mint', how='left', suffixes=('', '_m'))
D['c_fee_sol'] = D.x_fee / 1e9
D.to_parquet(f'{S}/all_feats.parquet')
P = D[D.top2].copy(); B8 = D[D.s_rsr_sol >= 8]
out = []
def tab(c, bins, pop=P, name='PICKS'):
    t = pop.assign(b=pd.cut(pop[c], bins, include_lowest=True)).groupby('b', observed=True).agg(n=('mint', 'size'), rug_pct=('rug', 'mean'), ret_pct=('ret', 'mean'))
    t['rug_pct'] *= 100; t['ret_pct'] *= 100
    out.append(f'{name}: {c}  (missing {pop[c].isna().sum()})'); out.append(t.round(1).to_string())
tab('c_multi_te_share', [0, 0.01, 0.9, 1]); tab('c_shared_tx_wallets', [0, 1, 2, 3, 20]) if 'c_shared_tx_wallets' in D else None
tab('c_n_wallets_shared_tx', [0, 1, 2, 3, 20])
tab('x_n_xfers', [0, 0.5, 20]); tab('c_fee_sol', [0, 0.0001, 0.0002, 0.001, 1]); tab('c_b01_round', [0, 0.01, 0.6, 1])
tab('c_w_prev_rugshare', [0, 0.1, 0.2, 0.4, 1]); tab('c_creator_left_sol', [-100, 2, 5, 15, 1e5]); tab('cp_n_1h', [0, 0.5, 3.5, 1e4])
tab('k_fund_gap_s', [-5, 5, 30, 300, 1e9]); tab('k_last_gap_s', [-5, 5, 30, 300, 1e9]); tab('k_fund_sol', [-1, 1.2, 3, 10, 1e6])
tab('k_funder_prev_rug_creator', [-0.1, 0.5, 1]); tab('m_xfer_rcpt_s1', [-0.1, 0.5, 9.5, 100]); tab('f_failed_s1', [-0.1, 0.5, 3.5, 1000])
tab('mt_tw_prev_n', [-0.1, 0.5, 3.5, 1000]); tab('mt_sha_prev_rug', [-0.1, 0.5, 1000]); tab('mt_img_prev_rug', [-0.1, 0.5, 1000])
tab('b_veteran_share', [0, 0.5, 0.9, 1])
# combos (illustration only, thresholds chosen after looking: in-sample)
P['tell_multi'] = P.c_multi_te_share > 0.9; P['tell_notip'] = P.x_n_xfers.fillna(0) == 0; P['tell_wrug'] = P.c_w_prev_rugshare > 0.2
P['tell_fund'] = P.k_fund_gap_s <= 5; P['n_tells'] = P[['tell_multi', 'tell_notip', 'tell_wrug', 'tell_fund']].sum(axis=1)
t = P.groupby('n_tells').agg(n=('mint', 'size'), rug_pct=('rug', 'mean'), ret_pct=('ret', 'mean'), live_buys=('live_n', 'sum'), live_sol=('live_net', 'sum'))
t['rug_pct'] *= 100; t['ret_pct'] *= 100
out.append('PICKS: number of tells (multi-wallet buy tx >0.9, no tip/fee transfer in create, early wallets past rug share >0.2, creator funded <=5 s before)  IN-SAMPLE')
out.append(t.round(2).to_string())
open(f'{S}/pick_buckets.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
