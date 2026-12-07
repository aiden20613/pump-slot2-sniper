"""4 Dec outcomes (paper bot outcomes.jsonl: same +30/-20/120 s slot-2 rule) -> cache/out_1204.parquet"""
import json, pandas as pd
T0 = 1796342400  # 2026-12-04 00:00 UTC
rows = []
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    d = json.loads(l)
    if d['ts'] >= T0 and not d.get('gap'): rows.append((d['mint'], d['ts'], d['ret'], d.get('secs')))
O = pd.DataFrame(rows, columns=['mint', 'ts', 'ret', 'secs']).drop_duplicates('mint', keep='first')
O['day'] = '2026-12-04'; O['s_rsr_sol'] = float('nan')
O.to_parquet('/root/aiden-bot/research/traps/cache/out_1204.parquet', index=False)
print(len(O), pd.to_datetime(O.ts.max(), unit='s'), (O.ret < -0.4).mean())
