import pandas as pd, numpy as np
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
S = '/root/.hermes/cache/scratch/rugstudy'
D = pd.read_parquet(f'{S}/beh.parquet')
R = D[D.rug]
cols = ['h_t_stop', 'h_peak_before_stop_x', 'h_pre_stop_x', 'h_stop_slot_end_x', 'h_crash_slot_span', 'h_crash_n_sellers', 'h_crash_top_seller_share',
        'h_crash_share_creator', 'h_crash_share_b01', 'h_crash_share_b2', 'h_crash_share_late', 'h_crash_share_unbought', 'h_crash_sell_sol', 'h_n_unbought_sellers', 'h_b01_sold_share_10s']
print(R[cols].describe(percentiles=[.1, .25, .5, .75, .9]).T.round(3))
# dominant role in crash window
sh = R[[f'h_crash_share_{r}' for r in ('creator', 'b01', 'b2', 'late', 'unbought')]].fillna(0)
dom = sh.idxmax(axis=1).str.replace('h_crash_share_', '')
print('dominant crash role', dom.value_counts().to_dict())
print('dominant>=0.5', (sh.max(axis=1) >= 0.5).mean())
print('busy vs quiet rugs', R.top10.value_counts().to_dict())
print(pd.crosstab(dom, R.top10))
print('rugs: s_rsr_sol, dev_sol, n_buyers01', R[['s_rsr_sol', 'dev_sol', 'n_buyers01', 'c_buy_sol_others01']].describe().round(2).T)
print('t_stop buckets', pd.cut(R.h_t_stop, [-1, 2, 5, 10, 20, 60, 121]).value_counts().sort_index().to_dict())
