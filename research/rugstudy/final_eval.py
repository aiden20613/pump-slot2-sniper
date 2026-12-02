"""Final feature table: relay (all launches) + RPC/meta/pf (sample, weighted) -> sep_all.csv, STAGE_3 helper tables."""
import pandas as pd, numpy as np, sys
sys.path.insert(0, '/root/aiden-bot/research/rugstudy'); import ev
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 30); pd.set_option('display.max_colwidth', 40)
S = '/root/.hermes/cache/scratch/rugstudy'
R = pd.read_parquet(f'{S}/feat_relay2.parquet')
R['c_shared_tx_wallets'] = R.c_n_wallets_shared_tx
R['c_fee_sol'] = R.x_fee / 1e9
relay_cols = ['c_multi_te_share', 'c_max_te_tx', 'c_shared_tx_wallets', 'c_b01_round', 'c_ata_first_share', 'c_cb_first_share', 'c_b01_top_share', 'c_b01_n_ge1', 'c_b01_med',
              'c_w_prev_rugshare', 'c_w_with_rug', 'c_w_known_share', 'c_no_xfer_create', 'x_n_xfers', 'c_fee_sol', 'x_cu', 'x_cu_limit', 'x_alt', 'x_n_keys', 'x_holders_after',
              'c_creator_pre_sol', 'c_creator_left_sol', 'c_host_risky', 'c_uri_ipfs', 'c_sym_eq_name', 'c_name_len', 'x_buyers_create', 'c_sol_s1_share', 'c_n_outer',
              's_rsr_sol', 'n_buyers01', 'dev_sol', 'cp_n_1h', 'k_full_crash6h', 'mtx_max', 'bw5', 'fp_tip', 'crash30', 'f1']
A1 = ev.eval_feats(R[['mint'] + [c for c in dict.fromkeys(relay_cols) if c in R.columns]].loc[:, lambda x: ~x.columns.duplicated()], relay_cols)
A1['src'] = 'relay'
F = pd.read_parquet(f'{S}/rpc_feats.parquet').merge(pd.read_parquet(f'{S}/failed01.parquet'), on='mint', how='left')
for c in ('f_failed_s1', 'f_ok_s1', 'f_failed_s0'): F.loc[F.m_early_missing == 1, c] = np.nan
F['k_fund_2s'] = (F.k_fund_gap_s <= 5).astype(float).where(F.k_fund_gap_s.notna())
F['k_fresh'] = (F.k_prior_n <= 2).astype(float).where(F.k_prior_n.notna())
rpc_cols = ['k_prior_n', 'k_age_s', 'k_last_gap_s', 'k_fund_gap_s', 'k_fund_2s', 'k_fund_sol', 'k_fresh', 'k_fund_plain', 'k_funder_prev_creator', 'k_funder_prev_rug_creator',
            'b_fresh_share', 'b_fresh_sol_share', 'b_veteran_share', 'b_prior_med', 'b_funded_60s_share', 'b_age_1h_share', 'b_n_zero',
            'm_xfer_s1', 'm_xfer_rcpt_s1', 'm_ata_tx_s1', 'm_nc_tx_s1', 'm_xfer_s2', 'm_ata_tx_s2', 'm_nc_tx_s2', 'm_n_failed', 'm_n_sigs',
            'h_xfer_rcpt_30s', 'u_n_sellers', 'u_xfer_to_sell_s', 'f_failed_s1', 'f_ok_s1', 'f_failed_s0']
A2 = ev.eval_feats(F, [c for c in rpc_cols if c in F.columns], weighted=True); A2['src'] = 'rpc'
M = pd.read_parquet(f'{S}/meta_feats.parquet')
meta_cols = [c for c in M.columns if c != 'mint' and M[c].dtype.kind in 'fiub' and M[c].nunique() > 1]
# meta JSON exists for all launches -> unweighted for JSON fields; image sha + pf fields only for sample -> weighted
w_cols = [c for c in meta_cols if c.startswith('pf_') or c.startswith('mt_sha') or c == 'mt_img_bytes']
A3 = ev.eval_feats(M, [c for c in meta_cols if c not in w_cols]); A3['src'] = 'meta'
A4 = ev.eval_feats(M, w_cols, weighted=True); A4['src'] = 'meta/pf (sample)'
A = pd.concat([A1, A2, A3, A4]).sort_values('sep', ascending=False)
A.to_csv(f'{S}/sep_all.csv', index=False)
print(A[['feat', 'src', 'auc_busy', 'auc_busy_given_f1', 'auc_pick', 'cov_busy', 'pick_risk20_rug', 'pick_lift', 'pick_rugs_caught', 'pick_risk20_ret', 'pick_rest_ret', 'n_risk']].round(3).to_string())
