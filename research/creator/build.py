"""Creator-wallet inputs per launch (join raw/<day>.parquet by mint to pipeline/launches) -> feats.parquet.

Per mint the earliest-received create tx. Inputs are NaN when the bot did not have the full create tx at decision
(fp_tx_at_decision False). 'user' = the wallet that signed the create (CreateEvent.user); 'creator' = the event's
creator field (differs from user on ~23% of launches, then usually not even in the tx).
"""
import glob
import numpy as np, pandas as pd

R = '/root/aiden-bot/research/creator'
NEW = ['cw_user_pre', 'cw_user_post', 'cw_dev_share', 'cw_spend_share', 'cw_creator_pre', 'cw_creator_is_user',
       'cw_pre_round', 'cw_tx_buyers', 'cw_tx_buy_sol', 'cw_oth_sig_pre', 'cw_fund_n', 'cw_fund_sol', 'cw_top_xfer_sol']

if __name__ == '__main__':
    X = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{R}/raw/*.parquet'))], ignore_index=True)
    X = X.sort_values('recv_us').drop_duplicates('mint', keep='first')
    L = pd.concat([pd.read_parquet(f, columns=['mint', 'day', 'creator', 'fp_tx_at_decision', 'dev_sol'])
                   for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))], ignore_index=True)
    L = L.drop_duplicates('mint', keep='first')
    M = L.merge(X, on='mint', how='left', suffixes=('', '_tx'))
    print(f'launches {len(L)}, create tx found {M.sig.notna().mean()*100:.2f}%, creator equal '
          f'{(M.creator == M.creator_tx)[M.sig.notna()].mean()*100:.2f}%, dev_sol == creator buy in tx '
          f'{((M.dev_sol - M.cr_buy_sol).abs() < 1e-6)[M.sig.notna()].mean()*100:.2f}%')
    up = M.us_pre.where(M.us_pre > 0)
    F = pd.DataFrame({'mint': M.mint})
    F['cw_user_pre'] = M.us_pre
    F['cw_user_post'] = M.us_post
    F['cw_dev_share'] = M.us_buy_sol / up
    F['cw_spend_share'] = (M.us_pre - M.us_post) / up
    F['cw_creator_pre'] = M.cw_pre
    F['cw_creator_is_user'] = (M.creator_tx == M.user).astype(float)
    F['cw_pre_round'] = (M.us_pre - (M.us_pre * 10).round() / 10).abs()
    F['cw_tx_buyers'] = M.tx_n_buyers
    F['cw_tx_buy_sol'] = M.tx_buy_sol
    F['cw_oth_sig_pre'] = M.oth_sig_pre
    F['cw_fund_n'] = M.fund_n
    F['cw_fund_sol'] = M.fund_sol
    F['cw_top_xfer_sol'] = M.top_xfer_sol
    off = ~M.fp_tx_at_decision.fillna(False).to_numpy() | M.sig.isna().to_numpy()
    F.loc[off, NEW] = np.nan
    F['day'] = M.day
    F.to_parquet(f'{R}/feats.parquet')
    print(F[NEW].describe().T.round(4).to_string())
