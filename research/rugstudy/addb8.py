import pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/rugstudy'
SM = pd.read_parquet(f'{S}/sample.parquet'); C = pd.read_parquet(f'{S}/coins.parquet')
pool = C[(~C.rug) & (~C.top10) & (C.s_rsr_sol >= 8) & (~C.mint.isin(SM.mint))]
add = pool.sample(n=500, random_state=11).assign(grp='ctl_busy8', prio=4, r=0.0)
SM2 = pd.concat([SM, add[SM.columns.intersection(add.columns)]], ignore_index=True)
SM2.to_parquet(f'{S}/sample.parquet.tmp'); import os; os.replace(f'{S}/sample.parquet.tmp', f'{S}/sample.parquet')
print(len(SM), '->', len(SM2), SM2.grp.value_counts().to_dict())
