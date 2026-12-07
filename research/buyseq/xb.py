"""BUYSEQ stage 1a: relay TradeEvents WITH the trader wallet for every launch of the V1F universe (facgate gfeat: 23 Oct -> 4 Dec
13:34 UTC), rel slot >= 0, ets - t0 <= 145 s. Decoding = research/skidea/xall.py (= research/exits/extract.py) + TradeEvent.user; reads logsNotification AND transactionNotification lines (create-tx dev buys only come in the full tx), deduped by (signature, event)
(bytes 57..89, stored as int64 of its first 8 bytes).
usage: xb.py targets            -> cache/targets.parquet (mid, mint, slot, t0, day, ts, ret, secs, signer, creator)
       xb.py extract FILES...   -> cache/tr/<day>_<HH>.parquet (NP-process pool, resumable per file)"""
import sys, os, gzip, zlib, re, base64, struct, json, glob
from multiprocessing import Pool
import numpy as np, pandas as pd
S = '/root/aiden-bot/research/buyseq/cache'
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')
def w64(s):
    return struct.unpack('<q', b58dec(s)[:8])[0]
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_RECV = re.compile(rb'"recv_us":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
KEYS = None; FULL = None; CS = None; T0 = None
def targets():
    G = pd.read_parquet('/root/aiden-bot/research/facgate/cache/gfeat.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs'])
    G = G[(G.day >= '2026-10-23') & ~((G.day == '2026-12-04') & (G.ts > 1796391262))].drop_duplicates('mint')
    C = pd.concat([pd.read_parquet(f, columns=['mint', 'cslot', 't0', 'signer', 'creator'])
                   for f in sorted(glob.glob('/root/aiden-bot/research/traps/cache/creates/*.parquet'))]).drop_duplicates('mint')
    T = G.merge(C, on='mint', how='inner').rename(columns={'cslot': 'slot'})
    T = T.sort_values('ts', kind='stable').reset_index(drop=True); T['mid'] = np.arange(len(T), dtype=np.int32)
    T['slot'] = T.slot.astype(np.int64); T['t0'] = T.t0.astype(np.int64)
    T.to_parquet(f'{S}/targets.parquet'); print('targets', len(T), 'of', len(G), T.day.min(), T.day.max(), 'ts!=t0', (T.ts != T.t0).sum())
def init():
    global KEYS, FULL, CS, T0
    T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint', 'slot', 't0'])
    KEYS = {}; FULL = {}
    for i, m in zip(T.mid, T.mint):
        b = b58dec(m); KEYS[base64.b64encode(b[1:25])] = int(i); FULL[int(i)] = b
    CS = T.slot.to_numpy(np.int64); T0 = T.t0.to_numpy(np.int64)
C = ('mid', 'slot', 'recv', 'seq', 'ets', 'isb', 'sol', 'tok', 'vsr', 'vtr', 'fee', 'cfee', 'user')
def work(f):
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    out = f'{S}/tr/{tag}.parquet'
    if os.path.exists(out): return tag, 'skip'
    cols = {k: [] for k in C}; err = ''; nl = 0; seen = set()
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                nl += 1
                if b'vdt/007m' not in line: continue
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
                    if slot < CS[mid] or ets - T0[mid] > 145: continue
                    sol, tok = struct.unpack_from('<QQ', d, 40)
                    user = struct.unpack_from('<q', d, 57)[0]
                    fee = struct.unpack_from('<Q', d, 161)[0] if len(d) >= 169 else -1
                    cfee = struct.unpack_from('<Q', d, 209)[0] if len(d) >= 217 else -1
                    for kk, v in zip(C, (mid, slot, recv, nl * 16 + k, ets, d[56], sol, tok, vsr, vtr, fee, cfee, user)):
                        cols[kk].append(v if (kk == 'user' or v < 2**63) else -1)
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    D = pd.DataFrame({k: np.array(cols[k], np.int64) for k in C})
    D.to_parquet(out + '.tmp', engine='pyarrow'); os.replace(out + '.tmp', out)
    with open(f'{S}/tr/{tag}.json', 'w') as fh: json.dump(dict(lines=nl, rows=len(D), err=err), fh)
    return tag, len(D), err
if __name__ == '__main__':
    if sys.argv[1] == 'targets': targets(); sys.exit()
    os.makedirs(f'{S}/tr', exist_ok=True)
    files = sys.argv[2:]
    with Pool(int(os.environ.get('NP', 3)), initializer=init) as pool:
        for r in pool.imap_unordered(work, files): print(r, flush=True)
