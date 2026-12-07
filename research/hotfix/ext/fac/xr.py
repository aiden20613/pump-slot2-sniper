"""Factory study relay extractor (pump-feed recordings only, read-only).
  xr.py targets         -> F/targets.parquet (same mid order as research/traces/tx.py targets, now incl. 28 Nov; checked)
  xr.py rugs FILES...   -> F/rt/<tag>.parquet: every TradeEvent (err:null) of RUG launches (ret < -0.4) with 0 <= ets - ts <= 150 s
                           (wallet, slot, rel, sig, ei, n_te, is_buy, sol, vsr, vtr, ets, recv_us)  -- for hindsight LABELS only
  xr.py tx FILES...     -> research/traces/tx.py extraction (rel <= 1 trades + create tx facts) into F/x/ (for 28 Nov)
5-process pool max (NP env), resumable per file.
"""
import sys, os, gzip, zlib, base64, struct, glob
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, "/root/aiden-bot/research/hotfix/ext/fac"); from facenv import CACHE, LFILES  # noqa: E402
sys.path.insert(0, '/root/aiden-bot/research/hotfix/ext/fac')
from rx import b58enc, RE_TE, RE_SLOT, RE_SIG, RE_RECV, u64
F = CACHE
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')
def targets():
    L = pd.concat([pd.read_parquet(f, columns=['mint', 'slot', 'ts', 'day']) for f in LFILES],
                  ignore_index=True).drop_duplicates('mint', keep='first').reset_index(drop=True)
    L['mid'] = np.arange(len(L), dtype=np.int32)
    if os.path.exists(f'{F}/targets.parquet'):  # cached extractions hold mids: the order of older launches must not change
        O = pd.read_parquet(f'{F}/targets.parquet', columns=['mid', 'mint'])
        n = min(len(O), len(L))
        assert (L.mint.iloc[:n].to_numpy() == O.mint.iloc[:n].to_numpy()).all(), 'mid order changed: rebuild the cache'
    L.to_parquet(f'{F}/targets.parquet.tmp'); os.replace(f'{F}/targets.parquet.tmp', f'{F}/targets.parquet')
    print('targets', len(L), L.day.min(), L.day.max())
KEYS = FULL = CS = TS = None
def init_rugs():
    global KEYS, FULL, CS, TS
    T = pd.read_parquet(f'{F}/targets.parquet', columns=['mid', 'mint', 'slot', 'ts'])
    R = pd.concat([pd.read_parquet(f, columns=['mint', 'ret']) for f in LFILES]).drop_duplicates('mint')
    rug = set(R.mint[R.ret < -0.4])
    KEYS = {}; FULL = {}
    for i, m in zip(T.mid, T.mint):
        if m not in rug: continue
        b = b58dec(m); KEYS[base64.b64encode(b[1:25])] = int(i); FULL[int(i)] = b
    CS = T.slot.to_numpy(np.int64); TS = T.ts.to_numpy(np.int64)
COLS = ['mid', 'slot', 'rel', 'sig', 'ei', 'n_te', 'is_buy', 'sol', 'user', 'ets', 'vsr', 'vtr', 'recv_us']
def work_rugs(f):
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    out = f'{F}/rt/{tag}.parquet'
    if os.path.exists(out): return tag, 'skip'
    rows = []; err = ''; seen = set()
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'vdt/007m' not in line or b'logsNotification' not in line[:2000] or b'"err":null' not in line: continue
                tes = RE_TE.findall(line); hit = None
                for ei, p in enumerate(tes):
                    mid = KEYS.get(p[12:44])
                    if mid is None: continue
                    if hit is None:
                        ms = RE_SLOT.search(line); mg = RE_SIG.search(line)
                        if not ms or not mg: break
                        slot = int(ms.group(1)); sig = mg.group(1).decode(); mr = RE_RECV.search(line[:400]); hit = True
                    if (sig, ei) in seen: continue
                    try: d = base64.b64decode(p + b'=' * (-len(p) % 4))
                    except Exception: continue
                    if len(d) < 129 or d[8:40] != FULL[mid]: continue
                    ets = struct.unpack_from('<q', d, 89)[0]
                    if ets - TS[mid] > 150 or slot < CS[mid]: continue
                    seen.add((sig, ei))
                    rows.append((mid, slot, int(slot - CS[mid]), sig, ei, len(tes), d[56], u64(d, 40) / 1e9, b58enc(d[57:89]), ets,
                                 u64(d, 97), u64(d, 105), int(mr.group(1)) if mr else -1))
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    pd.DataFrame(rows, columns=COLS).to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    return tag, len(rows), err
if __name__ == '__main__':
    mode = sys.argv[1]; files = sys.argv[2:]
    if mode == 'targets': targets(); sys.exit()
    np_ = int(os.environ.get('NP', 4))
    if mode == 'rugs':
        with Pool(np_, initializer=init_rugs) as pool:
            for r in pool.imap_unordered(work_rugs, files): print(r, flush=True)
    elif mode == 'tx':
        import tx
        tx.S = F
        with Pool(np_, initializer=tx.init) as pool:
            for r in pool.imap_unordered(tx.work, files): print(r, flush=True)
