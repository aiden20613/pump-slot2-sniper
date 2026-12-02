"""Full pump TradeEvents (sol, tokens, is_buy, ts, vsr, vtr, fee bps, creator fee bps, slot, recv_us, line seq) for the
target mints from pump-feed relay files, logsNotification lines only (err null), deduped by (signature, event bytes).
usage: extract.py <targets.parquet> <outdir> <files...>   (4-process pool, resumable per file)"""
import sys, os, gzip, zlib, re, base64, struct, json
from multiprocessing import Pool
import numpy as np, pandas as pd
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_RECV = re.compile(rb'"recv_us":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
KEYS = None; FULL = None
def init(tf):
    global KEYS, FULL
    T = pd.read_parquet(tf)
    KEYS = {base64.b64encode(b58dec(m)[1:25]): i for i, m in zip(T.mid, T.mint)}
    FULL = {i: b58dec(m) for i, m in zip(T.mid, T.mint)}
C = ('mid', 'slot', 'recv', 'seq', 'ets', 'isb', 'sol', 'tok', 'vsr', 'vtr', 'fee', 'cfee')
def work(args):
    f, outdir = args
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    out = f'{outdir}/{tag}.parquet'
    if os.path.exists(out): return tag, 'skip'
    cols = {k: [] for k in C}; err = ''; nl = 0; seen = set()
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                nl += 1
                if b'vdt/007m' not in line or b'logsNotification' not in line[:2000]: continue
                pds = RE_PD.findall(line)
                hit = [p for p in pds if p[12:44] in KEYS]
                if not hit: continue
                if b'"err":null' not in line: continue
                sig = RE_SIG.search(line).group(1); slot = int(RE_SLOT.search(line).group(1))
                m = RE_RECV.search(line); recv = int(m.group(1)) if m else 0
                for k, p in enumerate(hit):
                    if (sig, p) in seen: continue
                    seen.add((sig, p))
                    d = base64.b64decode(p + b'=' * (-len(p) % 4))
                    mid = KEYS[p[12:44]]
                    if d[8:40] != FULL[mid] or len(d) < 129: continue
                    sol, tok = struct.unpack_from('<QQ', d, 40)
                    ets, vsr, vtr = struct.unpack_from('<qQQ', d, 89)
                    fee = struct.unpack_from('<Q', d, 161)[0] if len(d) >= 169 else -1
                    cfee = struct.unpack_from('<Q', d, 209)[0] if len(d) >= 217 else -1
                    for kk, v in zip(C, (mid, slot, recv, nl * 16 + k, ets, d[56], sol, tok, vsr, vtr, fee, cfee)): cols[kk].append(v)
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    D = pd.DataFrame({k: np.array(cols[k], np.int64) for k in C})
    D.to_parquet(out)
    with open(f'{outdir}/{tag}.json', 'w') as fh: json.dump(dict(lines=nl, rows=len(D), err=err), fh)
    return tag, len(D), err
if __name__ == '__main__':
    tf, outdir, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(outdir, exist_ok=True)
    with Pool(4, initializer=init, initargs=(tf,)) as pool:
        for r in pool.imap_unordered(work, [(f, outdir) for f in files]): print(r, flush=True)
