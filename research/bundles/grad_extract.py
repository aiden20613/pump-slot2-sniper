"""Graduations (curve complete: real_token_reserves == 0 in a TradeEvent) from pump-feed relay files (relay-HH only).
Works for every quote: the token side of the curve is the same. Usage: grad_extract.py DAY [HOUR] -> out/grad-<day>.parquet"""
import os, sys, re, gzip, base64, struct, glob, zlib
import pandas as pd
OUT = '/root/aiden-bot/research/bundles/out'; os.makedirs(OUT, exist_ok=True)
B58 = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = B58[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
DT = bytes([189, 219, 127, 211, 78, 230, 97, 238])
PD = re.compile(r'Program data: (vdt/[A-Za-z0-9+/=]+)')  # 'vdt/' = base64 prefix of the TradeEvent discriminator
d = sys.argv[1]; hf = sys.argv[2] if len(sys.argv) > 2 else None
files = sorted(glob.glob(f'/root/pump-feed/data/frames/{d}/relay-[0-9][0-9].ndjson.gz'))
if hf: files = [f for f in files if f.endswith(f'relay-{hf}.ndjson.gz')]
rows, seen = [], set()
for f in files:
    try:
        with gzip.open(f, 'rt') as fh:
            for line in fh:
                if 'Program data: vdt/' not in line: continue
                for mm in PD.finditer(line):
                    try: bb = base64.b64decode(mm.group(1))
                    except Exception: continue
                    if bb[:8] != DT or len(bb) < 129: continue
                    rtr = struct.unpack_from('<Q', bb, 121)[0]
                    if rtr != 0: continue
                    mint = b58(bb[8:40])
                    if mint in seen: continue
                    seen.add(mint); rows.append((mint, struct.unpack_from('<q', bb, 89)[0]))
    except (EOFError, OSError, zlib.error, gzip.BadGzipFile):
        pass
pd.DataFrame(rows, columns=['mint', 'grad_ts']).to_parquet(f'{OUT}/grad-{d}{"-" + hf if hf else ""}.parquet')
print(d, len(files), 'files', len(rows), 'graduations', flush=True)
