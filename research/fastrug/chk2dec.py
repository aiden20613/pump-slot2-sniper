import json, pandas as pd, numpy as np
E1 = 1796169600
L = pd.read_parquet('/root/aiden-bot/research/fastrug/pl/launches/2026-12-02.parquet', columns=['mint', 'ts', 'ret', 'gap', 's_rsr_sol'])
print('table rows', len(L), 'ts range', pd.to_datetime(L.ts.min(), unit='s'), pd.to_datetime(L.ts.max(), unit='s'), 'ret nan', L.ret.isna().sum(), 'busy8', (L.s_rsr_sol >= 8).sum())
print(L.groupby((L.ts - E1) // 3600).size().to_string())
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if E1 <= o['ts'] < E1 + 12 * 3600: O[o['mint']] = o
print('outcomes.jsonl 2 Dec 00-12', len(O), 'in table', L.mint.isin(list(O)).sum())
Lo = L.set_index('mint').ret
diff = [(m, o['ret'], Lo.get(m)) for m, o in O.items() if m in Lo.index and np.isfinite(Lo.get(m))]
d = np.array([abs(a - b) for _, a, b in diff]); print('ret equal share', (d < 1e-9).mean(), len(d))
P = pd.read_parquet('/root/aiden-bot/pipeline/launches/2026-12-01.parquet', columns=['ts'])
print('1 Dec per hour', P.groupby((P.ts - E1 + 86400) // 3600).size().to_string())
