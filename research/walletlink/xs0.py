"""Slot 0-1 buyers (user wallets) of every launch in launch_whale.parquet, decoded from pump-feed relay TradeEvents.
usage: xs0.py <outdir> <relay files...>  (pool 5, resumable per file). Out: <outdir>/<day>_<HH>.parquet (mid, slot, user, sol, isb, sig)"""
import sys, os, gzip, re, base64, struct
from multiprocessing import Pool
import pandas as pd
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}; AL = ALPH.decode()
def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = AL[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
T = pd.read_parquet('/root/.hermes/cache/scratch/whale/launch_whale.parquet', columns=['mid', 'mint', 'slot'])
KEYS = {base64.b64encode(b58dec(m)[1:25]): (i, s) for i, m, s in zip(T.mid, T.mint, T.slot)}
def work(args):
    f, outdir = args
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    out = f'{outdir}/{tag}.parquet'
    if os.path.exists(out): return tag, 'skip'
    rows = []; seen = set(); err = ''
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'vdt/007m' not in line or b'"err":null' not in line: continue
                slot = None; sig = None
                for p in RE_PD.findall(line):
                    k = KEYS.get(p[12:44])
                    if k is None: continue
                    if slot is None:
                        slot = int(RE_SLOT.search(line).group(1)); sig = RE_SIG.search(line).group(1).decode()
                    if slot > k[1] + 1: continue
                    if (sig, p) in seen: continue
                    seen.add((sig, p))
                    raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                    if len(raw) < 113: continue
                    sol = struct.unpack_from('<Q', raw, 40)[0] / 1e9; isb = raw[56]
                    rows.append((k[0], slot, b58(raw[57:89]), sol, isb, sig))
    except EOFError: err = 'EOF'
    except Exception as e: err = repr(e)[:200]
    pd.DataFrame(rows, columns=['mid', 'slot', 'user', 'sol', 'isb', 'sig']).to_parquet(out + '.tmp'); os.rename(out + '.tmp', out)
    return tag, f'{len(rows)} {err}'
if __name__ == '__main__':
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    with Pool(5) as pool:
        for tag, msg in pool.imap_unordered(work, [(f, outdir) for f in sys.argv[2:]]): print(tag, msg, flush=True)
