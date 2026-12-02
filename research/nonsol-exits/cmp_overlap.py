"""Overlap check: this study's replay (10-09..11-29) vs research/nonsol-live (10-09..11-24) on the common days.
1) launches.jsonl.gz: the old file's lines must be a prefix of the new file's (same order).
2) table.parquet: rows of days <= 11-24 equal in every column (NaN == NaN), column by column (low memory)."""
import gzip, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
R = '/root/aiden-bot/research/nonsol-exits'; O = '/root/aiden-bot/research/nonsol-live'
out = []
n = 0; same = True
with gzip.open(f'{O}/replay_all/launches.jsonl.gz', 'rb') as a, gzip.open(f'{R}/replay_all/launches.jsonl.gz', 'rb') as b:
    for la in a:
        lb = b.readline(); n += 1
        if la != lb:
            same = False; out.append(f'launches.jsonl first difference at line {n}'); break
out.append(f'launches.jsonl: old file {n} lines; identical prefix of the new file: {same}')
do = pq.read_table(f'{O}/table.parquet', columns=['day']).column('day').to_numpy()
dn = pq.read_table(f'{R}/table.parquet', columns=['day']).column('day').to_numpy()
ko = do <= '2026-11-24'; kn = dn <= '2026-11-24'
out.append(f'table rows <= 11-24: old {ko.sum()} new {kn.sum()}; new rows 11-25..11-29: {(dn > "2026-11-24").sum()}')
colso = pq.ParquetFile(f'{O}/table.parquet').schema_arrow.names; colsn = pq.ParquetFile(f'{R}/table.parquet').schema_arrow.names
out.append(f'columns old {len(colso)} new {len(colsn)} same order: {colso == colsn}')
bad = []
if ko.sum() == kn.sum():
    for c in colso:
        if c.startswith('__index'): continue
        x = pq.read_table(f'{O}/table.parquet', columns=[c]).column(c).to_pandas()[ko].reset_index(drop=True)
        y = pq.read_table(f'{R}/table.parquet', columns=[c]).column(c).to_pandas()[kn].reset_index(drop=True)
        eq = (x == y) | (x.isna() & y.isna())
        if not eq.all(): bad.append((c, int((~eq).sum())))
    out.append(f'columns with any difference on days <= 11-24: {bad if bad else "none"} ({len(colso)} columns compared)')
txt = '\n'.join(out); print(txt); open(f'{R}/val_overlap.txt', 'w').write(txt + '\n')
