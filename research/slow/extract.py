# Extract compact pump TradeEvents for target SOL launches (20-24 Nov) from relay files.
# usage: extract.py <targets.parquet> <outdir> <file1> [file2 ...]   (4-process pool)
import sys, os, gzip, zlib, re, base64, struct, json
from multiprocessing import Pool
import numpy as np
import pandas as pd

ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
IDX = {c: i for i, c in enumerate(ALPH)}


def b58dec(s):
    n = 0
    for c in s.encode():
        n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')


RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)')
KEYS = None


def init(tf):
    global KEYS
    T = pd.read_parquet(tf)
    KEYS = {base64.b64encode(b58dec(m)[1:25]): i for i, m in zip(T.mid, T.mint)}


def work(args):
    f, outdir = args
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    out = f'{outdir}/{tag}.parquet'
    if os.path.exists(out):
        return tag, 'skip'
    cols = {k: [] for k in ('mid', 'slot', 'ets', 'isb', 'sol', 'vsr', 'user')}
    err = ''
    nl = 0
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                nl += 1
                if b'vdt/007m' not in line:
                    continue
                if b'logsNotification' not in line[:2000]:
                    continue
                pds = RE_PD.findall(line)
                hit = [p for p in pds if p[12:44] in KEYS]
                if not hit:
                    continue
                slot = int(RE_SLOT.search(line).group(1))
                for p in hit:
                    d = base64.b64decode(p + b'=' * (-len(p) % 4))
                    sol = struct.unpack_from('<Q', d, 40)[0]
                    tsv, vsr = struct.unpack_from('<qQ', d, 89)
                    cols['mid'].append(KEYS[p[12:44]])
                    cols['slot'].append(slot)
                    cols['ets'].append(tsv)
                    cols['isb'].append(d[56])
                    cols['sol'].append(sol)
                    cols['vsr'].append(vsr)
                    cols['user'].append(struct.unpack_from('<q', d, 57)[0])
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    D = pd.DataFrame({'mid': np.array(cols['mid'], np.int32), 'slot': np.array(cols['slot'], np.int64),
                      'ets': np.array(cols['ets'], np.int64), 'isb': np.array(cols['isb'], np.int8),
                      'sol': np.array(cols['sol'], np.int64), 'vsr': np.array(cols['vsr'], np.int64),
                      'user': np.array(cols['user'], np.int64)})
    D.to_parquet(out)
    with open(f'{outdir}/{tag}.json', 'w') as fh:
        json.dump(dict(lines=nl, rows=len(D), err=err), fh)
    return tag, len(D), err


if __name__ == '__main__':
    tf, outdir, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(outdir, exist_ok=True)
    with Pool(4, initializer=init, initargs=(tf,)) as pool:
        for r in pool.imap_unordered(work, [(f, outdir) for f in files]):
            print(r, flush=True)
