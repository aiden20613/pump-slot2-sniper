"""Parity: my relay traces vs the rug study's values (out/all_feats.parquet, window 26 Nov 12h - 27 Nov 12h)."""
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/traces'
A = pd.read_parquet('/root/aiden-bot/research/rugstudy/out/all_feats.parquet')
F = pd.read_parquet(f'{S}/traces.parquet')
J = A.merge(F, on='mint', how='left', suffixes=('_s', ''))
print('window launches', len(A), 'found in my table', J.mid.notna().sum())
pairs = [(c, c) for c in ('c_multi_te_share', 'c_max_te_tx', 'c_n_wallets_shared_tx', 'c_buys_per_wallet01', 'c_n_buy_tx01', 'c_fee_sol', 'x_n_xfers',
                          'x_jito_tip', 'x_cu_price', 'x_cu_limit', 'c_b01_round', 'x_cu', 'c_ata_first_share', 'c_cb_first_share', 'c_b01_top_share',
                          'c_b01_med', 'c_b01_n_ge1', 'c_creator_left_sol', 'c_creator_pre_sol', 'x_n_keys', 'x_alt', 'c_n_b01')]
pairs += [('c_w_prev_rugshare', 'cw_rugshare'), ('c_w_with_rug', 'cw_with_rug'), ('c_w_known', 'cw_known'), ('c_w_prev_launches', 'cw_prev'),
          ('c_w_prev_rugs', 'cw_rugs')]
rows = []
for s, m in pairs:
    a = J[s + '_s'] if s + '_s' in J else J[s]; b = J[m]
    a = pd.to_numeric(a, errors='coerce').astype(float); b = pd.to_numeric(b, errors='coerce').astype(float)
    both = a.notna() & b.notna()
    eq = np.isclose(a[both], b[both], rtol=1e-9, atol=1e-9)
    rows.append(dict(study=s, mine=m, study_nonnull=int(a.notna().sum()), mine_nonnull=int(b.notna().sum()), both=int(both.sum()), equal_pct=100 * eq.mean() if both.any() else np.nan))
# no-tip flag: study fills missing ctx with 'no transfer'
a = J['c_no_xfer_create_s'] if 'c_no_xfer_create_s' in J else J['c_no_xfer_create']
rows.append(dict(study='c_no_xfer_create', mine='c_no_xfer_create', both=int(J.c_no_xfer_create.notna().sum()),
                 equal_pct=100 * (a[J.c_no_xfer_create.notna()] == J.c_no_xfer_create[J.c_no_xfer_create.notna()]).mean()))
R = pd.DataFrame(rows); print(R.round(3).to_string(index=False))
R.to_csv('/root/aiden-bot/research/traces/parity_study.csv', index=False)
# full-history wallet trace vs window-only (what changes for the walk-forward)
print('full-history c_w_prev_rugshare non-null', J.c_w_prev_rugshare.notna().mean().round(3), 'window-only', J.cw_rugshare.notna().mean().round(3))
