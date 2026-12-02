"""All pump AMM (PumpSwap) buy/sell events of one day from pump-feed relay files (relay-HH only).
Usage: amm_extract.py DAY -> out/amm-<day>.parquet (ts, slot, sig, buy, base, quote, pool_base, pool_quote, pool, user)"""
import os, sys, re, gzip, base64, struct, glob, zlib, hashlib
import pandas as pd
OUT = '/root/aiden-bot/research/boost/out'; os.makedirs(OUT, exist_ok=True)
B58 = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = B58[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
disc = lambda n: hashlib.sha256(f'event:{n}'.encode()).digest()[:8]
BUY, SELL = disc('BuyEvent'), disc('SellEvent')
PB, PS = base64.b64encode(BUY)[:8].decode(), base64.b64encode(SELL)[:8].decode()
PD = re.compile(r'Program data: ((?:' + re.escape(PB) + '|' + re.escape(PS) + r')[A-Za-z0-9+/=]+)')
d = sys.argv[1]
rows, seen = [], set()
for f in sorted(glob.glob(f'/root/pump-feed/data/frames/{d}/relay-[0-9][0-9].ndjson.gz')):
    try:
        with gzip.open(f, 'rt') as fh:
            for line in fh:
                if PB not in line and PS not in line: continue
                si = line.find('"signature":"')
                if si < 0: continue
                sig = line[si + 13:line.index('"', si + 13)]
                if sig in seen: continue
                seen.add(sig)
                i = line.find('"slot":'); slot = int(line[i + 7:line.find(',', i)])
                for mm in PD.finditer(line):
                    try: bb = base64.b64decode(mm.group(1))
                    except Exception: continue
                    if len(bb) < 8 + 176: continue
                    p = bb[8:]; v = struct.unpack_from('<qQQQQQQQ', p, 0)
                    rows.append((v[0], slot, sig, bb[:8] == BUY, v[1], v[7], v[5], v[6], b58(p[112:144]), b58(p[144:176])))
    except (EOFError, OSError, zlib.error, gzip.BadGzipFile):
        pass
T = pd.DataFrame(rows, columns=['ts', 'slot', 'sig', 'buy', 'base', 'quote', 'pool_base', 'pool_quote', 'pool', 'user'])
T.to_parquet(f'{OUT}/amm-{d}.parquet')
print(d, len(T), 'amm events', T.pool.nunique(), 'pools', flush=True)
