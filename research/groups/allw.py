"""All launches Nov 1-27: creates + slot 0-1 buyers -> all_cr.parquet, all_e01.parquet (wallet, mint, ts)"""
import glob, pandas as pd
S = '/root/.hermes/cache/scratch/groups'
fs = sorted(glob.glob(f'{S}/x/*.cr.parquet'))
CR = pd.concat([pd.read_parquet(f, columns=['mint', 'slot', 'ts', 'name', 'symbol', 'user', 'creator']) for f in fs], ignore_index=True).drop_duplicates('mint')
CR.to_parquet(f'{S}/all_cr.parquet')
E = []
for f in fs:
    t = pd.read_parquet(f.replace('.cr.', '.tr.'), columns=['mint', 'rel', 'is_buy', 'sol', 'user', 'ets'])
    E.append(t[(t.rel <= 1) & (t.is_buy == 1)].groupby(['mint', 'user'], as_index=False).agg(sol=('sol', 'sum'), ets=('ets', 'min')))
E = pd.concat(E, ignore_index=True).drop_duplicates(['mint', 'user'])
E = E.merge(CR[['mint', 'ts', 'creator']], on='mint', how='left')
E.to_parquet(f'{S}/all_e01.parquet')
print(len(CR), len(E), E.ts.isna().mean())
print(CR.assign(d=pd.to_datetime(CR.ts, unit='s').dt.date).groupby('d').size().to_string())
