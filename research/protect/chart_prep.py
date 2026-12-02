"""chart_data.json for chart.py: actual + best 3 causal methods of the recorder window by net / |max DD| (one per signal group; NOT-causal bounds excluded)."""
import json, numpy as np, pandas as pd
P = '/root/.hermes/cache/scratch/protect'; O = '/root/aiden-bot/research/protect'
X = pd.read_pickle(f'{P}/res.pkl'); res = X['res']; W = X['W']
M = pd.read_csv(f'{O}/methods.csv')
M = M[~M.method.str.contains('NOT causal') & ~M.method.str.startswith('ACTUAL') & ((M.skip + M.sold) > 0)]
M['score'] = M.net / M.dd.abs()
M = M[~M.method.str.contains('TUNE-best')]
M['grp'] = M.method.str.split().str[0]
top = M.sort_values('score', ascending=False).drop_duplicates('grp').head(3).method.tolist()
def dd(c): return float((c - np.maximum.accumulate(np.maximum(c, 0))).min())
PLAIN = {'ACTUAL (live, no change)': 'LIVE actual',
 'B2 twitter reused (any) 24h | skip, else sell on arrival': 'Twitter link used by another launch in 24 h: skip (or sell at once if seen late)',
 'B2 twitter reused (any) 24h | skip only (causal)': 'Twitter link used by another launch in 24 h: skip',
 'B3 funded <= 5 s before, >= 5 SOL | skip, else sell on arrival': 'Creator got >= 5 SOL <= 5 s before launch: sell right after buying',
 'B1 image reused (any launch) 6h | skip only (causal)': 'Same image as an earlier launch (6 h): skip',
 'A2 factory detector >=0.3 (4-seed mean)': 'Factory detector P >= 0.3: skip'}
ser = []
for k in ['ACTUAL (live, no change)'] + top:
    c = np.cumsum(res[k][0]); ser.append(dict(label=PLAIN.get(k, k.replace(' | ', ', ')[:70]), cum=c.round(5).tolist(), dd=dd(c)))
days = [pd.Timestamp(d, tz='UTC').timestamp() for d in ('2026-11-29', '2026-11-30')]
json.dump(dict(t=W.opened.tolist(), series=ser, days=days, title=f'REAL live trades, recorder window 28 Nov 06:56 - 30 Nov 13:00 UTC ({len(W)} trades), live sizes'),
          open(f'{P}/chart_data.json', 'w'))
print(top)
