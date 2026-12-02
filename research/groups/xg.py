"""Group study extractor. Per relay file: all CreateEvents (mint, slot, name, symbol, user, creator), slot 0-1 TradeEvents
of every launch created in this file (+ our coins), and ALL TradeEvents with ets-t0 <= 900 s for our coins (trader wallet kept).
usage: xg.py <our.parquet> <outdir> files...   (4 procs, resumable)"""
import sys, os, gzip, zlib, re, base64, struct, json
from multiprocessing import Pool
import pandas as pd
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
RE_TE = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_CE = re.compile(rb'Program data: (G3KpTd7r[A-Za-z0-9+/=]+)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
OUR = None
def init(f):
    global OUR
    T = pd.read_parquet(f)
    OUR = {base64.b64encode(b58dec(m)[1:25]): (b58dec(m), int(s), int(t)) for m, s, t in zip(T.mint, T.c_slot, T.t0)}
def rstr(d, o):
    n = struct.unpack_from('<I', d, o)[0]; return d[o + 4:o + 4 + n].decode('utf-8', 'replace'), o + 4 + n
def work(a):
    f, od = a
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    if os.path.exists(f'{od}/{tag}.tr.parquet'): return tag, 'skip'
    cre = {}; crows = []; trows = []; err = ''; seen = set()
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'logsNotification' not in line[:2000]: continue
                if b'"err":null' not in line: continue
                hasce = b'G3KpTd7r' in line; haste = b'vdt/007m' in line
                if not (hasce or haste): continue
                ms = RE_SLOT.search(line); mg = RE_SIG.search(line)
                if not ms or not mg: continue
                slot = int(ms.group(1)); sig = mg.group(1).decode()
                if hasce:
                    for p in RE_CE.findall(line):
                        try:
                            d = base64.b64decode(p + b'=' * (-len(p) % 4))
                            nm, o = rstr(d, 8); sy, o = rstr(d, o); uri, o = rstr(d, o)
                            mint = d[o:o + 32]; user = d[o + 64:o + 96]; creator = d[o + 96:o + 128]; ts = struct.unpack_from('<q', d, o + 128)[0]
                        except Exception: continue
                        k = base64.b64encode(mint[1:25])
                        if k not in cre:
                            cre[k] = (mint, slot); crows.append((b58enc(mint), slot, ts, nm, sy, b58enc(user), b58enc(creator), sig))
                if haste:
                    for ei, p in enumerate(RE_TE.findall(line)):
                        k = p[12:44]; o = OUR.get(k); c = cre.get(k)
                        if o is None and c is None: continue
                        if (sig, ei) in seen: continue
                        try: d = base64.b64decode(p + b'=' * (-len(p) % 4))
                        except Exception: continue
                        if len(d) < 105: continue
                        if o is not None:
                            if d[8:40] != o[0]: continue
                            cs = o[1]; ets = struct.unpack_from('<q', d, 89)[0]
                            if ets - o[2] > 900 and slot > cs + 1: continue
                        else:
                            if d[8:40] != c[0]: continue
                            cs = c[1]
                            if slot > cs + 1: continue
                        seen.add((sig, ei))
                        sol, tok = struct.unpack_from('<QQ', d, 40); ets = struct.unpack_from('<q', d, 89)[0]
                        trows.append((b58enc(d[8:40]), slot, slot - cs, sig, ei, d[56], sol / 1e9, tok / 1e6, b58enc(d[57:89]), ets))
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    pd.DataFrame(crows, columns=['mint', 'slot', 'ts', 'name', 'symbol', 'user', 'creator', 'sig']).to_parquet(f'{od}/{tag}.cr.parquet')
    pd.DataFrame(trows, columns=['mint', 'slot', 'rel', 'sig', 'ei', 'is_buy', 'sol', 'tok', 'user', 'ets']).to_parquet(f'{od}/{tag}.tr.tmp')
    os.replace(f'{od}/{tag}.tr.tmp', f'{od}/{tag}.tr.parquet')
    json.dump(dict(cr=len(crows), tr=len(trows), err=err), open(f'{od}/{tag}.json', 'w'))
    return tag, len(crows), len(trows), err
if __name__ == '__main__':
    of, od, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(od, exist_ok=True)
    with Pool(4, initializer=init, initargs=(of,)) as pool:
        for r in pool.imap_unordered(work, [(f, od) for f in files]): print(r, flush=True)
