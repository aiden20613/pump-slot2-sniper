"""Hourly seed-mean cumulative SOL (seeds 1-4, 30 Oct-25 Nov) per chosen rule -> research/exits/cum_hourly.csv (for plot.py)."""
import pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/exits'; O = '/root/aiden-bot/research/exits'
RU = pd.read_csv(f'{S}/rules.csv'); rid = dict(zip(RU.name, RU.rule))
SHOW = ['TP+30 SL-20 120s', 'TP+30 SL-20 300s', 'TP+30 SL-20 600s', 'TP+30 SL-30 300s', 'TP+30 SL-60 120s', 'TP+50 SL-20 120s', 'TP+100 SL-60 120s', 'TP+100 SL-20 120s']
C = pd.read_parquet(f'{S}/cum.parquet'); C = C[(C.seed > 0) & C.rule.isin([rid[n] for n in SHOW])]
C['h'] = (C.ts // 3600 * 3600).astype(int)
grid = np.arange(C.h.min(), C.h.max() + 3600, 3600)
out = {'h': grid}
for n in SHOW:
    x = C[C.rule == rid[n]].groupby(['seed', 'h']).sol.sum().unstack(0).reindex(grid).fillna(0).cumsum()
    out[n] = x.mean(1).to_numpy()
pd.DataFrame(out).to_csv(f'{O}/cum_hourly.csv', index=False); print('ok', len(grid))
