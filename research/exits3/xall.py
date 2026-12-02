"""exits3 copy of exits2/xall.py: TradeEvents for ALL launches (to 29 Nov), rel slot >= 0, ets - ts <= 130 s; cache in research/exits3/cache.
Same decoding as research/exits/extract.py; keeps only trades with rel slot >= 0 and ets - launch ts <= 310 s.
step 1:  xall.py targets            -> scratch/exits2/targets.parquet (mid, mint, slot, ts, day, ret, secs, gap)
step 2:  xall.py extract FILES...   -> scratch/exits2/tr/<day>_<HH>.parquet (5-process pool, resumable per file)"""
import sys, os, gzip, zlib, re, base64, struct, json, glob
from multiprocessing import Pool
import numpy as np, pandas as pd
S = '/root/aiden-bot/research/exits3/cache'
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_RECV = re.compile(rb'"recv_us":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
KEYS = None; FULL = None; CS = None; T0 = None
def targets():
    L = pd.concat([pd.read_parquet(f, columns=['mint', 'slot', 'ts', 'day', 'ret', 'secs', 'gap', 'why', 'hole'])
                   for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))], ignore_index=True)
    L = L.drop_duplicates('mint', keep='first').reset_index(drop=True)
    L['mid'] = np.arange(len(L), dtype=np.int32)
    L.to_parquet(f'{S}/targets.parquet'); print('launches', len(L), L.day.min(), L.day.max())
def init():
    global KEYS, FULL, CS, T0
    T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint', 'slot', 'ts'])
    KEYS = {}; FULL = {}
    for i, m in zip(T.mid, T.mint):
        b = b58dec(m); KEYS[base64.b64encode(b[1:25])] = int(i); FULL[int(i)] = b
    CS = T.slot.to_numpy(np.int64); T0 = T.ts.to_numpy(np.int64)
C = ('mid', 'slot', 'recv', 'seq', 'ets', 'isb', 'sol', 'tok', 'vsr', 'vtr', 'fee', 'cfee')
def work(f):
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    out = f'{S}/tr/{tag}.parquet'
    if os.path.exists(out): return tag, 'skip'
    cols = {k: [] for k in C}; err = ''; nl = 0; seen = set()
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                nl += 1
                if b'vdt/007m' not in line or b'logsNotification' not in line[:2000]: continue
                pds = RE_PD.findall(line)
                hit = [p for p in pds if p[12:44] in KEYS]
                if not hit or b'"err":null' not in line: continue
                sig = RE_SIG.search(line).group(1); slot = int(RE_SLOT.search(line).group(1))
                m = RE_RECV.search(line); recv = int(m.group(1)) if m else 0
                for k, p in enumerate(hit):
                    if (sig, p) in seen: continue
                    seen.add((sig, p))
                    d = base64.b64decode(p + b'=' * (-len(p) % 4))
                    mid = KEYS[p[12:44]]
                    if d[8:40] != FULL[mid] or len(d) < 129: continue
                    ets, vsr, vtr = struct.unpack_from('<qQQ', d, 89)
                    if slot < CS[mid] or ets - T0[mid] > 130: continue
                    sol, tok = struct.unpack_from('<QQ', d, 40)
                    fee = struct.unpack_from('<Q', d, 161)[0] if len(d) >= 169 else -1
                    cfee = struct.unpack_from('<Q', d, 209)[0] if len(d) >= 217 else -1
                    for kk, v in zip(C, (mid, slot, recv, nl * 16 + k, ets, d[56], sol, tok, vsr, vtr, fee, cfee)): cols[kk].append(v if v < 2**63 else -1)
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    D = pd.DataFrame({k: np.array(cols[k], np.int64) for k in C})
    D.to_parquet(out + '.tmp', engine='pyarrow'); os.replace(out + '.tmp', out)
    with open(f'{S}/tr/{tag}.json', 'w') as fh: json.dump(dict(lines=nl, rows=len(D), err=err), fh)
    return tag, len(D), err
if __name__ == '__main__':
    if sys.argv[1] == 'targets': targets(); sys.exit()
    files = sys.argv[2:]
    with Pool(int(os.environ.get('NP', 5)), initializer=init) as pool:
        for r in pool.imap_unordered(work, files): print(r, flush=True)
