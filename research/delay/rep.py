import pandas as pd, numpy as np, sys
G=pd.read_csv(sys.argv[1]); pers=sys.argv[2].split(',') if len(sys.argv)>2 else ['TUNE','TEST','NEW','D2','NEW+D2']
pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
for m in ['V1F','V0']:
  base=G[(G.model==m)&(G['var']=='STORED')].set_index(['seed','per']).dd
  for per in pers:
    K=G[(G.model==m)&(G.per==per)].copy()
    K['better']=K.dd.to_numpy()>base.reindex(list(zip(K.seed,K.per))).to_numpy()+1e-9
    A=K.groupby('var').agg(sol_day=('sol_day','mean'),dd_mean=('dd','mean'),dd_worst=('dd','min'),better_dd=('better','sum'),
       buys_day=('buys_day','mean'),rug=('rug','mean'),tp=('tp','mean'),mSOL_buy=('mSOL_buy','mean'),n=('seed','nunique'))
    A=A.sort_values(['dd_mean','sol_day'],ascending=[False,False])
    print(f'== {m} {per}'); print(A.round(3).to_string())
