import pandas as pd, numpy as np, sys
sys.path.insert(0, '/root/aiden-bot/research/rugstudy'); import ev
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
S = '/root/.hermes/cache/scratch/rugstudy'
D = pd.read_parquet(f'{S}/feat_relay.parquet')
D['c_no_xfer_create'] = (D.x_n_xfers.fillna(0) == 0).astype(float)
D['c_ata_first_share'] = np.nan
T = pd.read_parquet(f'{S}/trades.parquet', columns=['mint', 'rel', 'is_buy', 'user', 'sol', 'outer', 'n_te', 'sig'])
b = T[(T.rel <= 1) & (T.is_buy == 1)].merge(D[['mint', 'creator']], on='mint'); b = b[b.user != b.creator]
g = b.groupby('mint')
f2 = pd.DataFrame({'c_ata_first_share': g.apply(lambda x: (x.outer == 'ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL').mean()),
                   'c_cb_first_share': g.apply(lambda x: (x.outer == 'ComputeBudget111111111111111111111111111111').mean()),
                   'c_sys_first_share': g.apply(lambda x: (x.outer == '11111111111111111111111111111111').mean()),
                   'c_max_te_tx': g.n_te.max(),
                   'c_n_wallets_shared_tx': g.apply(lambda x: x.groupby('sig').user.nunique().max())}).reset_index()
D = D.drop(columns=['c_ata_first_share']).merge(f2, on='mint', how='left')
D['c_host_risky'] = D.c_uri_host.isin(['turbo-gateway.com', 'meta.sdfgsdfsdf.uk']).astype(float)
D.to_parquet(f'{S}/feat_relay2.parquet')
cols = [c for c in D.columns if (c.startswith('c_') or c.startswith('x_')) and D[c].dtype.kind in 'fiub' and D[c].nunique() > 1]
cols += ['s_rsr_sol', 'mtx_max', 'k_full_crash6h', 'n_buyers01', 'bw5', 'fp_tip', 'cu_price', 'tip_lamports', 'alt', 'fp_n_signers', 'payer_buy', 'dev_sol', 'cr_prev', 'w_known', 'w_mean', 'cp_n_1h', 'crash30', 'f1']
A = ev.eval_feats(D[['mint'] + [c for c in cols if c in D.columns and c not in ('rug',)]].loc[:, lambda x: ~x.columns.duplicated()], [c for c in dict.fromkeys(cols)])
A.to_csv(f'{S}/sep_relay.csv', index=False)
print(A.round(3).head(50).to_string())
