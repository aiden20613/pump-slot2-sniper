import pandas as pd, glob
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'dev_sol', 's_buy_sol', 'n_buyers01', 'ret', 'secs', 'day']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-11-*.parquet'))])
L['fac'] = (L.dev_sol.between(0.7, 1.05)) & (L.s_buy_sol - L.dev_sol >= 8) & (L.n_buyers01 >= 8)
L['rug'] = L.ret < -0.4
L['fastrug'] = L.rug & (L.secs <= 20)
L = L.reset_index(drop=True)
L['fr'] = L.fac & L.rug; L['ffr'] = L.fac & L.fastrug
d = L.groupby('day').agg(launches=('mint', 'size'), fac=('fac', 'sum'), fac_rug=('fr', 'sum'), fac_fastrug=('ffr', 'sum'), all_rug=('rug', 'sum'))
d['fac_rug_sh'] = (d.fac_rug / d.fac).round(2)
print(d.to_string())
