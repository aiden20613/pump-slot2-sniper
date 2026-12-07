import pandas as pd, numpy as np, glob
M = pd.read_parquet('/root/aiden-bot/research/fac2/cache/meta.parquet', columns=['mint','day','ts','ret','s_rsr_sol'])
M['busy8'] = M.s_rsr_sol >= 8
g = M.groupby('day').agg(n=('mint','size'), busy=('busy8','sum'), rug=('ret', lambda r: (r < -0.4).mean()))
g['busyrug'] = M[M.busy8].groupby('day').ret.apply(lambda r: (r < -0.4).mean())
print(g.tail(15)); print('total busy', M.busy8.sum(), 'rows', len(M))
L = pd.read_parquet('/root/aiden-bot/pipeline-fac/cache/labels.parquet'); print(L.columns.tolist(), len(L)); print(L.head(2).T)
import os
print(sorted(os.listdir('/root/aiden-bot/research/fac2/cache/scores'))[-12:])
print(sorted(os.listdir('/root/aiden-bot/pipeline-fac/cache/rt'))[-3:], sorted(os.listdir('/root/aiden-bot/pipeline-fac/cache/x'))[-3:])
