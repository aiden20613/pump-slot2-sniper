"""skidea targets = every launch the V1F walk-forward trains/trades on (hotfix/ext/cache/meta: 9 Oct - 2 Dec 17:30 UTC),
with create slot/ts from the pipeline launch tables (read-only) + hotfix/ext 2 Dec table. -> cache/targets.parquet"""
import glob, numpy as np, pandas as pd
S = '/root/aiden-bot/research/skidea/cache'
M = pd.read_parquet('/root/aiden-bot/research/hotfix/ext/cache/meta.parquet', columns=['mint', 'day', 'ts', 'ret'])
fs = sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
fs = [f for f in fs if '2026-12-02' not in f] + ['/root/aiden-bot/research/hotfix/ext/pl/launches/2026-12-02.parquet']
L = pd.concat([pd.read_parquet(f, columns=['mint', 'slot', 'ts']) for f in fs], ignore_index=True).drop_duplicates('mint', keep='first')
T = M.drop_duplicates('mint').merge(L.rename(columns={'ts': 'ts_l'}), on='mint', how='left')
print('meta', len(M), 'targets', len(T), 'no slot', T.slot.isna().sum(), 'ts mismatch', (T.ts != T.ts_l).sum())
T = T[T.slot.notna()].reset_index(drop=True); T['slot'] = T.slot.astype(np.int64)
T['mid'] = np.arange(len(T), dtype=np.int32)
T[['mid', 'mint', 'slot', 'ts', 'day', 'ret']].to_parquet(f'{S}/targets.parquet'); print(T.day.min(), T.day.max(), len(T))
