"""XB.npy = XL.npy (146 V1F inputs, learner rows) ++ 7 wallet own-PnL inputs (wfeat, point-in-time)."""
import json, numpy as np, pandas as pd
C = '/root/aiden-bot/research/traps/cache'
TW = ['tw_known', 'tw_worst', 'tw_best', 'tw_wmean', 'tw_lose_sh', 'tw_ntrap', 'tw_fixed']
X = np.load(f'{C}/XL.npy', mmap_mode='r'); M = pd.read_parquet(f'{C}/ML.parquet', columns=['mint', 'day'])
W = pd.read_parquet(f'{C}/wfeat.parquet').set_index('mint').reindex(M.mint)
for c in ('tw_known', 'tw_ntrap', 'tw_fixed'): W[c] = W[c].fillna(0)
print('rows with early-buyer data', W.index.isin(pd.read_parquet(f'{C}/wfeat.parquet', columns=['mint']).mint).mean())
print(W[TW].describe().T.to_string())
out = np.lib.format.open_memmap(f'{C}/XB.npy', mode='w+', dtype=np.float64, shape=(X.shape[0], X.shape[1] + len(TW)))
for a in range(0, X.shape[0], 100000):
    b = min(a + 100000, X.shape[0]); out[a:b, :X.shape[1]] = X[a:b]; out[a:b, X.shape[1]:] = W[TW].to_numpy(np.float64)[a:b]
out.flush(); json.dump(TW, open(f'{C}/cols_tw.json', 'w')); print('XB', out.shape)
