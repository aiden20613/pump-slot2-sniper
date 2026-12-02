"""Decode slot 0-1 pump TradeEvents (buys and sells, all users) for target launches from pump-feed relay files.

usage: ebx.py <targets.parquet: mint, slot> <outdir> <relay files...>    (4-process pool, resumable per file)
Only logsNotification lines (like the engine). Keeps trades with slot <= create slot + 1.
TradeEvent layout: disc 8 | mint 32 | sol u64 @40 | token u64 @48 | is_buy u8 @56 | user 32 @57 | ts i64 @89.
"""
import sys, os, gzip, zlib, re, base64, struct, json
from multiprocessing import Pool
import pandas as pd

ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
IDX = {c: i for i, c in enumerate(ALPH)}
def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')
def b58enc(b):
    n = int.from_bytes(b, 'big'); out = bytearray()
    while n:
        n, r = divmod(n, 58); out.append(ALPH[r])
    pad = len(b) - len(b.lstrip(b'\0'))
    return (ALPH[0:1] * pad + bytes(reversed(out))).decode()

RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)')
RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
RE_RECV = re.compile(rb'"recv_us":(\d+)')
KEYS = None

def init(tf):
    global KEYS
    T = pd.read_parquet(tf)
    KEYS = {base64.b64encode(b58dec(m)[1:25]): (m, int(s)) for m, s in zip(T.mint, T.slot)}

def work(args):
    f, outdir = args
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    out = f'{outdir}/{tag}.parquet'
    if os.path.exists(out) and not os.environ.get('FORCE_' + tag.replace('-', '_')): return tag, 'skip'
    rows = []; err = ''
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'logsNotification' not in line[:2000]: continue
                pds = RE_PD.findall(line)
                if not pds: continue
                hit = [(p, KEYS[p[12:44]]) for p in pds if p[12:44] in KEYS]
                if not hit: continue
                slot = int(RE_SLOT.search(line).group(1))
                hit = [(p, k) for p, k in hit if slot <= k[1] + 1]
                if not hit: continue
                sig = RE_SIG.search(line).group(1).decode(); recv = int(RE_RECV.search(line).group(1))
                for ei, (p, (m, cs)) in enumerate(hit):
                    d = base64.b64decode(p + b'=' * (-len(p) % 4))
                    if b58enc(d[8:40]) != m: continue
                    sol, tok = struct.unpack_from('<QQ', d, 40)
                    user = b58enc(d[57:89]); tsv = struct.unpack_from('<q', d, 89)[0]
                    rows.append((m, slot, slot - cs, recv, sig, ei, d[56], sol / 1e9, user, tsv))
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    D = pd.DataFrame(rows, columns=['mint', 'slot', 'rel', 'recv_us', 'sig', 'ei', 'is_buy', 'sol', 'user', 'ets'])
    D['file'] = tag
    D.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    json.dump({'rows': len(D), 'err': err}, open(f'{outdir}/{tag}.json', 'w'))
    return tag, len(D), err

if __name__ == '__main__':
    tf, outdir, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(outdir, exist_ok=True)
    with Pool(4, initializer=init, initargs=(tf,)) as pool:
        for r in pool.imap_unordered(work, [(f, outdir) for f in files]):
            print(r, flush=True)
