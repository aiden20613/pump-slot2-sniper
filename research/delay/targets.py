"""Delayed-entry study: target mints = union of picks (s >= cut) of V0 (old F1 walk-forward) and V1F, seeds 1-4,
30 Oct - 2 Dec, plus every real live f1 buy since 24 Nov (data-live/trades.jsonl, create slot/t0 from decisions.jsonl).
-> cache/targets.parquet (mid, mint, slot, ts, src)"""
import json, os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/f1fix')
R = '/root/aiden-bot/research/delay'; os.makedirs(f'{R}/cache/tr', exist_ok=True)
import importlib.util
spec = importlib.util.spec_from_file_location('f1e', '/root/aiden-bot/research/f1fix/eval.py')
os.environ['PERS'] = 'TUNE,TEST,NEW,D2'
f1e = importlib.util.module_from_spec(spec); spec.loader.exec_module(f1e)
picks = set()
for v in ('V0', 'V1F'):
    for seed in (1, 2, 3, 4):
        F = f1e.scores(v, seed); P = F[F.s >= F.cut]
        picks |= set(P.index); print(v, seed, len(P), flush=True)
T = pd.read_parquet('/root/aiden-bot/research/f1fix/cache/targets.parquet', columns=['mint', 'slot', 'ts'])
T = T.drop_duplicates('mint').set_index('mint')
A = T.loc[T.index.intersection(list(picks))].reset_index(); A['src'] = 'pick'
print('picks', len(picks), 'with target', len(A))
# live buys since 24 Nov
t24 = 1795478400  # 2026-11-24 00:00 UTC
dec = {}
with open('/root/aiden-bot/data-live/decisions.jsonl') as fh:
    for line in fh:
        if '"c_slot"' not in line: continue
        d = json.loads(line)
        if d.get('t0', 0) < t24: continue
        dec[d['mint']] = (d['c_slot'], d['t0'])
live = []
with open('/root/aiden-bot/data-live/trades.jsonl') as fh:
    for line in fh:
        d = json.loads(line)
        if d.get('t0', 0) and d['t0'] >= t24: live.append(d['mint'])
live = set(live); print('live mints', len(live))
rows = []
for m in live:
    if m in set(A.mint): continue
    if m in T.index: rows.append((m, int(T.slot[m]), int(T.ts[m]), 'live'))
    elif m in dec: rows.append((m, int(dec[m][0]), int(dec[m][1]), 'live'))
B = pd.DataFrame(rows, columns=['mint', 'slot', 'ts', 'src'])
A = pd.concat([A, B], ignore_index=True)
A['mid'] = np.arange(len(A), dtype=np.int32)
A.to_parquet(f'{R}/cache/targets.parquet'); print('targets', len(A), A.src.value_counts().to_dict())
assert pd.Timestamp(t24, unit='s') == pd.Timestamp('2026-11-24')
