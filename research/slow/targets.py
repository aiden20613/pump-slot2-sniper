import pandas as pd
days = ['2026-11-20', '2026-11-21', '2026-11-22', '2026-11-23', '2026-11-24']
L = pd.concat([pd.read_parquet(f'/root/aiden-bot/pipeline/launches/{d}.parquet').assign(day=d) for d in days], ignore_index=True)
L = L.drop_duplicates('mint').reset_index(drop=True)
L['mid'] = range(len(L))
L.to_parquet('/root/.hermes/cache/scratch/slow/launches.parquet')
L[['mint', 'mid']].to_parquet('/root/.hermes/cache/scratch/slow/targets.parquet')
print(L.groupby('day').size(), L.ts.min(), L.ts.max())
