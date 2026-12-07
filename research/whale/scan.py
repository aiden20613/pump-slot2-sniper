"""Whale-ride scan: per relay hour file, all pump TradeEvents of table launches within [t0-2, t0+180] s,
plus (all days) every single buy >= 15 SOL on any mint, plus CreateEvents (mint,name,symbol,ts) for days without a table.
usage: scan.py <targets.parquet> <outdir> <files...>   (pool <= 8, resumable per file). Read-only on recordings."""
import sys, os, gzip, re, base64, struct
from multiprocessing import Pool
import numpy as np, pandas as pd
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
AL = ALPH.decode()
def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = AL[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_CR = re.compile(rb'Program data: (G3KpTd7rY3[A-Za-z0-9+/=]+)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
KEYS = None; T0 = None
def init(tf):
    global KEYS, T0
    T = pd.read_parquet(tf)
    KEYS = {base64.b64encode(b58dec(m)[1:25]): i for i, m in zip(T.mid, T.mint)}
    T0 = dict(zip(T.mid, T.ts))
def rd_str(raw, o):
    n = struct.unpack_from('<I', raw, o)[0]; return raw[o + 4:o + 4 + n].decode('utf-8', 'replace'), o + 4 + n
C = ('mid', 'slot', 'ets', 'isb', 'sol', 'vsr', 'vtr', 'user')
def work(args):
    f, outdir = args
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    out = f'{outdir}/{tag}.parquet'
    if os.path.exists(out): return tag, 'skip'
    cols = {k: [] for k in C}; W = []; CR = []; seen = set(); err = ''
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'Program data' not in line or b'"err":null' not in line: continue
                if b'G3KpTd7rY3' in line:
                    for p in RE_CR.findall(line):
                        try:
                            raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                            nm, o = rd_str(raw, 8); sy, o = rd_str(raw, o); _, o = rd_str(raw, o)
                            CR.append((b58(raw[o:o + 32]), nm, sy, b58(raw[o + 64:o + 96]) if len(raw) >= o + 96 else ''))
                        except Exception: pass
                if b'vdt/007m' not in line: continue
                pds = RE_PD.findall(line); sig = None; slot = None
                for p in pds:
                    i = KEYS.get(p[12:44])
                    big = False
                    if i is None:
                        # cheap pre-check for big buys on non-table mints: decode only
                        pass
                    raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                    if len(raw) < 113: continue
                    sol = struct.unpack_from('<Q', raw, 40)[0] / 1e9; isb = raw[56]
                    if i is None and not (isb and sol >= 15): continue
                    if sig is None:
                        sig = RE_SIG.search(line).group(1); slot = int(RE_SLOT.search(line).group(1))
                    if (sig, p) in seen: continue
                    seen.add((sig, p))
                    ets = struct.unpack_from('<q', raw, 89)[0]; vsr, vtr = struct.unpack_from('<QQ', raw, 97)
                    user = b58(raw[57:89]) if sol >= 3 else ''
                    if isb and sol >= 15:
                        W.append((b58(raw[8:40]), slot, ets, sol, vsr / 1e9, user))
                    if i is None: continue
                    t0 = T0[i]
                    if ets < t0 - 2 or ets > t0 + 180: continue
                    for k, v in zip(C, (i, slot, ets, isb, sol, vsr / 1e9, vtr / 1e6, user)): cols[k].append(v)
    except EOFError:
        err = 'EOF'
    except Exception as e:
        err = repr(e)[:200]
    pd.DataFrame(cols).to_parquet(out + '.tmp.parquet')
    pd.DataFrame(W, columns=['mint', 'slot', 'ets', 'sol', 'vsr', 'user']).to_parquet(f'{outdir}/W_{tag}.parquet')
    pd.DataFrame(CR, columns=['mint', 'name', 'symbol', 'creator']).to_parquet(f'{outdir}/CR_{tag}.parquet')
    os.rename(out + '.tmp.parquet', out)
    return tag, f'{len(cols["mid"])} ev {len(W)} whale {len(CR)} cr {err}'
if __name__ == '__main__':
    tf, outdir = sys.argv[1], sys.argv[2]; os.makedirs(outdir, exist_ok=True)
    files = sys.argv[3:]; np_ = int(os.environ.get('NPROC', '8'))
    with Pool(np_, initializer=init, initargs=(tf,)) as p:
        for tag, s in p.imap_unordered(work, [(f, outdir) for f in files]):
            print(tag, s, flush=True)
