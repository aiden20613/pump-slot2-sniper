"""Bundle layout per launch, SOL vs non-SOL vs Mayhem, from pump-feed relay recordings only (relay-HH, not .fill).
Launch list: pf/all_creates.parquet (built from pump-feed). Trades in the create slot (slot 0) and slot 1, decoded from
TradeEvent 'Program data'. Uses token amounts only (identical curve for every quote), so no price conversion is needed.
Usage: bundle_extract.py DAY [HOUR_FILTER]  -> out/<day>.parquet"""
import os, sys, re, gzip, base64, struct, glob, zlib
import pandas as pd, numpy as np
OUT = '/root/aiden-bot/research/bundles/out'; os.makedirs(OUT, exist_ok=True)
B58 = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = B58[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
DT = bytes([189, 219, 127, 211, 78, 230, 97, 238])
d = sys.argv[1]; hf = sys.argv[2] if len(sys.argv) > 2 else None
A = pd.read_parquet('/root/.hermes/cache/scratch/pf/all_creates.parquet',
                    columns=['mint', 'slot', 'creator', 'quote_mint', 'mayhem', 'day'])
A = A[A.day == d]
smap = dict(zip(A.mint, A.slot))
slots = set(A.slot) | set(A.slot + 1)
files = sorted(glob.glob(f'/root/pump-feed/data/frames/{d}/relay-[0-9][0-9].ndjson.gz'))
if hf: files = [f for f in files if f.endswith(f'relay-{hf}.ndjson.gz')]
nxt = (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
if not hf and os.path.exists(f'/root/pump-feed/data/frames/{nxt}/relay-00.ndjson.gz'):
    files.append(f'/root/pump-feed/data/frames/{nxt}/relay-00.ndjson.gz')
seen, rows = set(), []
for f in files:
    try:
        with gzip.open(f, 'rt') as fh:
            for line in fh:
                if 'Program data: ' not in line: continue
                i = line.find('"slot":')
                if i < 0: continue
                try: slot = int(line[i + 7:line.find(',', i)])
                except Exception: continue
                if slot not in slots: continue
                si = line.find('"signature":"')
                if si < 0: continue
                sig = line[si + 13:line.index('"', si + 13)]
                if sig in seen: continue
                seen.add(sig)
                for mm in re.finditer(r'Program data: ([A-Za-z0-9+/=]+)', line):
                    try: bb = base64.b64decode(mm.group(1))
                    except Exception: continue
                    if bb[:8] != DT or len(bb) < 89: continue
                    mint = b58(bb[8:40]); s0 = smap.get(mint)
                    if s0 is None or slot - s0 not in (0, 1): continue
                    _, tok, buy = struct.unpack_from('<QQ?', bb, 40)
                    rows.append((mint, slot - s0, sig, b58(bb[57:89]), tok / 1e6, bool(buy)))
    except (EOFError, OSError, zlib.error, gzip.BadGzipFile):
        pass
T = pd.DataFrame(rows, columns=['mint', 'ds', 'sig', 'user', 'tok', 'buy'])
T.to_parquet(f'{OUT}/{d}{"-" + hf if hf else ""}.trades.parquet')
print(d, len(files), 'files', len(T), 'trades', T.mint.nunique(), 'mints', flush=True)
