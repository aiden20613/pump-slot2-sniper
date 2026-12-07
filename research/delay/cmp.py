import pandas as pd
G=pd.read_csv('runs_all.csv'); F=pd.read_csv('/root/aiden-bot/research/f1fix/runs_final.csv')
F=F[F['var'].isin(['V0','V1F'])&F.per.isin(['TUNE','TEST','NEW','D2'])]
a=G[G['var'].isin(['STORED','T0'])].pivot_table(index=['model','seed','per'],columns='var',values=['sol_day','dd'])
a.columns=[f'{x}_{y}' for x,y in a.columns]
b=F.set_index(['var','seed','per'])[['sol_day','dd']]; b.index.names=['model','seed','per']; b.columns=['f1fix_sol_day','f1fix_dd']
J=a.join(b); pd.set_option('display.width',200); print(J.round(3).groupby(level=['model','per']).mean().round(3).to_string())
print('max abs diff STORED vs f1fix sol_day',(J.sol_day_STORED-J.f1fix_sol_day).abs().max(),'dd',(J.dd_STORED-J.f1fix_dd).abs().max())
