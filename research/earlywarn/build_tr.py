import glob, pandas as pd
S='/root/.hermes/cache/scratch/earlywarn'
D=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/tr/*.parquet'))],ignore_index=True)
D=D.drop_duplicates(['sig','mint','isb','sol','tok','vsr','vtr'])
T=pd.read_parquet(f'{S}/trades.parquet')
D=D.merge(T[['mint','c_slot']].drop_duplicates('mint'),on='mint'); D['rel']=D.slot-D.c_slot
D=D.sort_values(['mint','slot','recv','seq']).reset_index(drop=True)
D.to_parquet(f'{S}/curve.parquet')
print(len(D), D.mint.nunique(), 'of', T.mint.nunique())
