import pandas as pd, numpy as np
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
R = pd.read_parquet('/root/aiden-bot/research/fac2/char_rugs.parquet')
O = R[R.lab == 'other_rug'].copy()
O['fast'] = O.t_dump <= 6
O['crew1'] = O.dumper_role.isin(['creator', 'b0']) & (O.top_share >= 0.8)
O['pk'] = pd.cut(O.peak_mc, [0, 50, 72, 90, 1e9], labels=['<50', '50-72', '72-90', '>90'])
print('other rugs: fast(<=6s) x crew1 x peak, per period')
O['per'] = np.where(O.day >= '2026-11-29', 'C 29Nov-1Dec', np.where(O.day >= '2026-11-26', 'B 26-28Nov', 'A 20-25Nov'))
nd = {'A 20-25Nov': 6, 'B 26-28Nov': 3, 'C 29Nov-1Dec': 3}
t = O.groupby(['fast', 'crew1', 'pk', 'per'], observed=True).size().unstack('per').fillna(0)
print((t / pd.Series(nd)).round(1).to_string())
# dumper reuse: wallets dumping >= 3 coins in the window, per group
W = R[R.day >= '2026-11-20']
vc = W.groupby('dumper').agg(n=('mid', 'size'), new=('grp', lambda s: (s == 'NEW low-peak fast').sum()), fac=('grp', lambda s: (s == 'old factory').sum()),
                             oth=('grp', lambda s: (s == 'other rug').sum()), first=('day', 'min'), last=('day', 'max'),
                             role_b0=('dumper_role', lambda s: (s == 'b0').mean()), tdump=('t_dump', 'median'), peak=('peak_mc', 'median'),
                             buy=('dumper_buy_sol', 'median'), dev=('dev_sol', 'median')).sort_values('n', ascending=False)
print('\ntop dumper wallets 20 Nov-1 Dec'); print(vc.head(25).assign(w=lambda d: d.index.str[:8]).reset_index(drop=True).to_string())
# per-day count of coins dumped by a 'repeat dumper' (wallet seen dumping >= 3 coins EARLIER) - causal-ish view of machine reuse
W = W.sort_values('ts'); W['prev_dumps'] = W.groupby('dumper').cumcount()
print('\nshare of rugs whose dumper had dumped >=2 earlier coins (since 20 Nov), by group x period')
W['per'] = np.where(W.day >= '2026-11-29', 'C', np.where(W.day >= '2026-11-26', 'B', 'A'))
print(W.groupby(['grp', 'per']).prev_dumps.apply(lambda s: (s >= 2).mean()).unstack().round(2))
# NEW: dumper buy size relative to the curve, dev 0, slot-0 buy
N = R[R.grp == 'NEW low-peak fast']
print('\nNEW: dumper buy SOL quantiles', N.dumper_buy_sol.quantile([.1, .25, .5, .75, .9]).round(2).to_dict())
print('NEW: dev_sol==0 share', (N.dev_sol == 0).mean().round(2), ' dumper=creator share', (N.dumper_role == 'creator').mean().round(2))
print('NEW creator-dumpers: dev_sol quantiles', N[N.dumper_role == 'creator'].dev_sol.quantile([.25, .5, .75]).round(2).to_dict())
print('NEW b0-dumpers: dumper buy quantiles', N[N.dumper_role == 'b0'].dumper_buy_sol.quantile([.25, .5, .75]).round(2).to_dict(), 'dev', N[N.dumper_role == 'b0'].dev_sol.quantile([.25, .5, .75]).round(2).to_dict())
print('NEW: sells before trigger window at rel<=2 (SOL) median', N.sells_before.median())
print('NEW: n_buyers01 dist', N.n_buyers01.value_counts().sort_index().to_dict())
print('NEW: trig_rel quantiles', N.trig_rel.quantile([.1, .25, .5, .75, .9]).to_dict())
F = R[R.grp == 'old factory']
for nm, g in (('NEW', N), ('old factory', F), ('other', R[R.grp == 'other rug'])):
    p = g[g.pick]
    print(f'{nm}: F1 picks {len(p)}, their ret mean {p.ret.mean():.3f}, entry_mc med {p.entry_mc.median():.1f}, peak med {p.peak_mc.median():.1f}, t_dump med {p.t_dump.median()}')
