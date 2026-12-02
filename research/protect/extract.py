"""Curve TradeEvents (first 150 s) of our live mints in the recorder window, from pump-feed relay files (copy of
research/earlywarn/extract.py with our trade list). usage: extract.py files...  -> scratch/protect/tr/<tag>.parquet (NP procs, resumable;
the current hour is partial: EOFError caught, re-run with REDO=tag to refresh it)"""
import sys, os, gzip, zlib, re, base64, struct, json
from multiprocessing import Pool
import pandas as pd
P = '/root/.hermes/cache/scratch/protect'
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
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
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_RECV = re.compile(rb'"recv_us":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
KEYS = None
def init():
    global KEYS
    T = pd.read_parquet(f'{P}/trades.parquet')
    T = T[T.opened >= float(os.environ.get('T0', 1796288000 - 300000))]
    KEYS = {base64.b64encode(b58dec(m)[1:25]): b58dec(m) for m in T.mint}
def work(f):
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    out = f'{P}/tr/{tag}.parquet'
    if os.path.exists(out) and tag not in os.environ.get('REDO', ''): return tag, 'skip'
    rows = []; err = ''; seen = set(); nl = 0
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                nl += 1
                if b'vdt/007m' not in line or b'logsNotification' not in line[:2000]: continue
                hit = [p for p in RE_PD.findall(line) if p[12:44] in KEYS]
                if not hit or b'"err":null' not in line: continue
                sig = RE_SIG.search(line).group(1).decode(); slot = int(RE_SLOT.search(line).group(1))
                m = RE_RECV.search(line); recv = int(m.group(1)) if m else 0
                for ei, p in enumerate(hit):
                    if (sig, p) in seen: continue
                    seen.add((sig, p))
                    d = base64.b64decode(p + b'=' * (-len(p) % 4))
                    if len(d) < 129 or d[8:40] != KEYS[p[12:44]]: continue
                    sol, tok = struct.unpack_from('<QQ', d, 40)
                    ets, vsr, vtr = struct.unpack_from('<qQQ', d, 89)
                    fee = struct.unpack_from('<Q', d, 161)[0] if len(d) >= 169 else -1
                    cfee = struct.unpack_from('<Q', d, 209)[0] if len(d) >= 217 else -1
                    rows.append((b58enc(d[8:40]), slot, recv, nl * 16 + ei, sig, ets, d[56], sol, tok, vsr, vtr, min(fee, 2**62), min(cfee, 2**62), b58enc(d[57:89])))
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    D = pd.DataFrame(rows, columns=['mint', 'slot', 'recv', 'seq', 'sig', 'ets', 'isb', 'sol', 'tok', 'vsr', 'vtr', 'fee', 'cfee', 'user'])
    D.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    json.dump(dict(lines=nl, rows=len(D), err=err), open(f'{P}/tr/{tag}.json', 'w'))
    return tag, len(D), err
if __name__ == '__main__':
    os.makedirs(f'{P}/tr', exist_ok=True)
    with Pool(int(os.environ.get('NP', 3)), initializer=init) as pool:
        for r in pool.imap_unordered(work, sys.argv[1:]): print(r, flush=True)
