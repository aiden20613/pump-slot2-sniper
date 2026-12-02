import pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/rugmodel'
pd.set_option('display.width', 250)
T = pd.read_parquet(f'{S}/trades.parquet')
O = ['base', 'full VETO 0.3', 'nowal VETO 0.3', 'full HALF 0.3', 'full VETO 0.3 + R1', 'R1 no-double repeat name 1h', 'C10 rug memory']
D = T[T.option.isin(O) & (T.day >= '2026-11-02')].groupby(['option', 'day']).sol.sum().unstack(0)[O] / 4
print('SOL per day (4-seed mean):'); print(D.round(3).to_string())
G = pd.read_csv(f'{S}/grid_runs.csv')
x = G[G.option.isin(O) & G.period.isin(['TEST', 'TUNE2-16'])].pivot_table(index=['option'], columns=['period', 'seed'], values=['sol_day', 'dd'])
print('\nper seed:'); print(x.round(3).to_string())
# removed buys under full VETO 0.3, TEST: count, rugs, mean ret
v = T[(T.option == 'full VETO 0.3') & (T.day >= '2026-11-17') & ~T.bought]
print(f'\nfull VETO 0.3 TEST removed buys: {len(v)/4:.0f}/seed, rug share {(v.ret < -0.4).mean():.3f}, mean ret {v.ret.mean()*100:+.1f}%, base SOL {v.base_sol.sum()/4:+.3f}/seed')
k = T[(T.option == 'full VETO 0.3') & (T.day >= '2026-11-17') & T.bought]
print(f'kept: rug share {(k.ret < -0.4).mean():.3f}, mean ret {k.ret.mean()*100:+.1f}%')
v = T[(T.option == 'full VETO 0.3') & (T.day >= '2026-11-02') & (T.day <= '2026-11-16') & ~T.bought]
print(f'full VETO 0.3 TUNE2-16 removed: {len(v)/4:.0f}/seed, rug share {(v.ret < -0.4).mean():.3f}, mean ret {v.ret.mean()*100:+.1f}%, base SOL {v.base_sol.sum()/4:+.3f}/seed')
