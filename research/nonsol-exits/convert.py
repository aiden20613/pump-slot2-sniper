"""Copy of research/nonsol-live/convert.py with the day range extended to 2026-11-29:
replay_all/launches.jsonl.gz (engine --scope all research export) -> launches/<day>.parquet (daily.py's SCHEMA +
quote_mint, init_vqr, entry/exit reserves, day; output order kept). Parsed with json (exact floats)."""
import datetime as dt, gzip, json, os, sys, time
import pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, '/root/aiden-bot/learner')
from daily import SCHEMA  # read-only import of the live learner's table schema
R = '/root/aiden-bot/research/nonsol-exits'
LAST = '2026-11-29'
SRC = os.environ.get('SRC', f'{R}/replay_all/launches.jsonl.gz'); OUTD = os.environ.get('OUTD', f'{R}/launches')
os.makedirs(OUTD, exist_ok=True)
SC = SCHEMA.append(pa.field('quote_mint', pa.string())).append(pa.field('init_vqr', pa.int64()))
for c in ('entry_vsr', 'entry_vtr', 'entry_fee_bps', 'exit_vsr', 'exit_vtr', 'exit_fee_bps'):
    SC = SC.append(pa.field(c, pa.float64()))
t0 = time.time()
rows, cur, n, n_other = [], None, 0, 0
def flush(d, rows):
    t = pa.Table.from_pylist(rows, schema=SC)
    t = t.append_column('day', pa.array([d] * len(t), pa.string()))
    pq.write_table(t, f'{OUTD}/{d}.parquet.tmp', compression='zstd')
    os.replace(f'{OUTD}/{d}.parquet.tmp', f'{OUTD}/{d}.parquet')
    print(f'[{time.time()-t0:5.0f}s] {d}: {len(t)} rows, non-SOL {sum(r.get("quote_mint") is not None for r in rows)}', flush=True)
byday = {}
with gzip.open(SRC, 'rt') as f:
    for line in f:
        x = json.loads(line)
        d = dt.datetime.fromtimestamp(x['ts'], dt.timezone.utc).date().isoformat()
        if d > LAST or d < '2026-10-09':
            n_other += 1; continue
        byday.setdefault(d, []).append(x)
        old = (dt.date.fromisoformat(d) - dt.timedelta(days=2)).isoformat()
        for o in sorted(k for k in byday if k <= old):
            flush(o, byday.pop(o))
for o in sorted(byday):
    flush(o, byday.pop(o))
print(f'rows outside 10-09..{LAST}:', n_other)
