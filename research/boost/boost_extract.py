"""BOOST mode in our own recordings: pump AMM pool creations (graduations) and the first 15 min of pool buys/sells.
pump-feed relay files only. Usage: boost_extract.py DAY -> out/boost-<day>-{pools,trades}.parquet"""
import os, sys, re, gzip, base64, struct, glob, zlib, hashlib
import pandas as pd
OUT = '/root/aiden-bot/research/boost/out'; os.makedirs(OUT, exist_ok=True)
B58 = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = B58[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
disc = lambda n: hashlib.sha256(f'event:{n}'.encode()).digest()[:8]
BUY, SELL, CP = disc('BuyEvent'), disc('SellEvent'), disc('CreatePoolEvent')
assert list(BUY) == [103, 244, 82, 31, 44, 245, 119, 119] and list(SELL) == [62, 47, 55, 10, 165, 3, 220, 42]
PD = re.compile(r'Program data: ([A-Za-z0-9+/=]+)')
d = sys.argv[1]
files = sorted(glob.glob(f'/root/pump-feed/data/frames/{d}/relay-[0-9][0-9].ndjson.gz'))
pools, trades, seen = [], [], set()
for f in files:
    try:
        with gzip.open(f, 'rt') as fh:
            for line in fh:
                if 'pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA' not in line: continue
                si = line.find('"signature":"')
                if si < 0: continue
                sig = line[si + 13:line.index('"', si + 13)]
                if sig in seen: continue
                seen.add(sig)
                i = line.find('"slot":'); slot = int(line[i + 7:line.find(',', i)])
                for k, mm in enumerate(PD.finditer(line)):
                    try: bb = base64.b64decode(mm.group(1))
                    except Exception: continue
                    h, p = bb[:8], bb[8:]
                    if h == CP and len(p) >= 197:
                        ts = struct.unpack_from('<q', p, 0)[0]
                        pools.append(dict(ts=ts, slot=slot, sig=sig, creator=b58(p[10:42]), base_mint=b58(p[42:74]),
                                          quote_mint=b58(p[74:106]), base_in=struct.unpack_from('<Q', p, 108)[0],
                                          quote_in=struct.unpack_from('<Q', p, 116)[0], pool=b58(p[165:197])))
                    elif (h == BUY or h == SELL) and len(p) >= 176:
                        v = struct.unpack_from('<qQQQQQQQ', p, 0)
                        trades.append(dict(ts=v[0], slot=slot, sig=sig, k=k, buy=h == BUY, base=v[1], pool_base=v[5],
                                           pool_quote=v[6], quote=v[7], pool=b58(p[112:144]), user=b58(p[144:176])))
    except (EOFError, OSError, zlib.error, gzip.BadGzipFile):
        pass
P = pd.DataFrame(pools); T = pd.DataFrame(trades)
P.to_parquet(f'{OUT}/boost-{d}-pools.parquet')
T = T[T.pool.isin(set(P.pool))] if len(P) else T.iloc[:0]
T.to_parquet(f'{OUT}/boost-{d}-trades.parquet')
print(d, len(files), 'files', len(P), 'pools', len(T), 'trades on new pools', flush=True)
