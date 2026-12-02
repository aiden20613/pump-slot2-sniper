"""targets.parquet (mint, slot) for ebx.py: pipeline launches DAY0..DAY1 (+ optional extra parquet with mint, slot)."""
import sys, glob, pandas as pd
d0, d1, out = sys.argv[1], sys.argv[2], sys.argv[3]
fl = [f for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if d0 <= f[-18:-8] <= d1]
T = pd.concat([pd.read_parquet(f, columns=['mint', 'slot']) for f in fl])
for x in sys.argv[4:]:
    T = pd.concat([T, pd.read_parquet(x, columns=['mint', 'slot'])])
T = T.drop_duplicates('mint', keep='first')
T.to_parquet(out); print(len(T), [f[-18:-8] for f in fl])
