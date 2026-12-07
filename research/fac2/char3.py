import pandas as pd, numpy as np
pd.set_option('display.width', 250)
R = pd.read_parquet('/root/aiden-bot/research/fac2/char_rugs.parquet')
R['bw'] = R.dumper.fillna('').str.startswith('bwamJzzt')
b = R[R.bw]
print('bwam coins', len(b)); print(pd.crosstab(b.day, b.grp))
print('bwam t_dump', b.t_dump.describe().round(1).to_dict()); print('bwam peak', b.peak_mc.quantile([.1, .25, .5, .75, .9]).round(1).to_dict())
print('bwam role', b.dumper_role.value_counts().to_dict(), 'buy amounts', (b.dumper_buy_sol * 1.0125).round(2).value_counts().head(10).to_dict())
print('bwam dev_sol when creator', (b[b.dumper_role == 'creator'].dev_sol * 1.0125).round(2).value_counts().head(8).to_dict())
print('bwam top_share', b.top_share.quantile([.1, .5]).to_dict(), 'n_sellers', b.n_sellers.median(), 'ret', b.ret.median(), 'picks', b.pick.sum())
# solo-dump candidate rule (no mcap): non-factory rug, dumper = slot-0 wallet (creator or b0) with own buy >= 3 SOL (creator: dev_sol),
# top_share >= 0.8, dump <= T s
R['own_buy'] = np.where(R.dumper_role == 'creator', R.dev_sol, R.dumper_buy_sol)
for T in (4, 6, 8, 10, 15):
    for mb in (1, 3, 5):
        m = (R.lab == 'other_rug') & R.dumper_role.isin(['creator', 'b0']) & (R.top_share >= 0.8) & (R.t_dump <= T) & (R.own_buy >= mb)
        pdays = R[m].groupby('day').size()
        print(f'T<={T:2d}s buy>={mb}: per day 20-25 {pdays.loc[:"2026-11-25"].mean():5.1f}  26-28 {pdays.loc["2026-11-26":"2026-11-28"].mean():5.1f}  29-1 {pdays.loc["2026-11-29":].mean():5.1f}'
              f'  | bwam covered {m[R.bw].mean():.0%}  NEW(peak rule) covered {m[R.grp == "NEW low-peak fast"].mean():.0%}  share of other rugs {m[R.lab == "other_rug"].mean():.0%}'
              f'  picks {int((m & R.pick).sum())} (ret {R[m & R.pick].ret.mean():.2f})  peak med {R[m].peak_mc.median():.0f}')
