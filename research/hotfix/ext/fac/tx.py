"""Relay-only trace extraction for EVERY launch in pipeline/launches (9 Oct -> 27 Nov), one pass per relay file.
Same decoding as rugstudy/rx.py (ctx_facts for full create txs; TradeEvents from logsNotification lines, err:null, n_te = TradeEvents
in the tx, outer = first invoke [1] program), but targets come from the launch tables (mint, slot) and only trades at
rel = slot - create slot <= 1 are kept (what is known at our end-of-slot-1 decision).
  tx.py targets           -> S/targets.parquet
  tx.py extract FILES...  -> S/x/tr_<tag>.parquet, S/x/cx_<tag>.parquet   (5-process pool, resumable per file)
"""
import sys, os, gzip, zlib, re, base64, struct, json, glob
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, "/root/aiden-bot/research/hotfix/ext/fac"); from facenv import CACHE, LFILES  # noqa: E402
sys.path.insert(0, '/root/aiden-bot/research/hotfix/ext/fac')
from rx import b58enc, ctx_facts, RE_TE, RE_SLOT, RE_SIG, RE_RECV, RE_INV1, u64
S = CACHE
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')
KEYS = FULL = CS = None
def targets():
    L = pd.concat([pd.read_parquet(f, columns=['mint', 'slot', 'ts', 'day']) for f in LFILES],
                  ignore_index=True).drop_duplicates('mint', keep='first').reset_index(drop=True)
    L['mid'] = np.arange(len(L), dtype=np.int32); L.to_parquet(f'{S}/targets.parquet'); print('targets', len(L), L.day.min(), L.day.max())
def init():
    global KEYS, FULL, CS
    T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint', 'slot'])
    KEYS = {}; FULL = {}
    for i, m in zip(T.mid, T.mint):
        b = b58dec(m); KEYS[base64.b64encode(b[1:25])] = int(i); FULL[int(i)] = b
    CS = T.slot.to_numpy(np.int64)
def work(f):
    tag = f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
    if os.path.exists(f'{S}/x/tr_{tag}.parquet'): return tag, 'skip'
    tr = []; cx = []; err = ''; seen = set()
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'transactionNotification' in line[:300]:
                    try:
                        c = ctx_facts(json.loads(line))
                        if c.get('mint'):
                            cx.append(dict(mint=c['mint'], c_sig=c['sig'], c_slot=c['slot'], payer=c['payer'], n_signers=len(c['signers']), n_keys=c['n_keys'],
                                           alt_n=c['alt_n'], cu_limit=c['cu_limit'], cu_price=c['cu_price'], tips=sum(c['tips'] or []), n_xfers=len(c['xfers']),
                                           fee=c['fee'], cu=c['cu'], n_te=c['n_te'], inner_buys=json.dumps(c['inner_buys']), holders_after=c['holders_after'],
                                           bal=json.dumps(c['bal']), late=c['late'], recv_us=c['recv_us']))
                    except Exception:
                        pass
                    continue
                if b'vdt/007m' not in line or b'logsNotification' not in line[:2000] or b'"err":null' not in line: continue
                tes = RE_TE.findall(line); hit = None
                for ei, p in enumerate(tes):
                    mid = KEYS.get(p[12:44])
                    if mid is None: continue
                    if hit is None:
                        ms = RE_SLOT.search(line); mg = RE_SIG.search(line)
                        if not ms or not mg: break
                        slot = int(ms.group(1)); sig = mg.group(1).decode(); mr = RE_RECV.search(line[:400])
                        inv = RE_INV1.findall(line); outer = inv[0].decode() if inv else None; hit = True
                    rel = slot - CS[mid]
                    if rel > 1 or rel < 0 or (sig, ei) in seen: continue
                    try: d = base64.b64decode(p + b'=' * (-len(p) % 4))
                    except Exception: continue
                    if len(d) < 129 or d[8:40] != FULL[mid]: continue
                    seen.add((sig, ei))
                    tr.append((mid, slot, int(rel), sig, ei, len(tes), d[56], u64(d, 40) / 1e9, b58enc(d[57:89]), int(mr.group(1)) if mr else -1, outer))
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    pd.DataFrame(cx, columns=['mint', 'c_sig', 'c_slot', 'payer', 'n_signers', 'n_keys', 'alt_n', 'cu_limit', 'cu_price', 'tips', 'n_xfers', 'fee', 'cu', 'n_te',
                              'inner_buys', 'holders_after', 'bal', 'late', 'recv_us']).to_parquet(f'{S}/x/cx_{tag}.parquet')
    pd.DataFrame(tr, columns=['mid', 'slot', 'rel', 'sig', 'ei', 'n_te', 'is_buy', 'sol', 'user', 'recv_us', 'outer']).to_parquet(f'{S}/x/tr_{tag}.tmp')
    os.replace(f'{S}/x/tr_{tag}.tmp', f'{S}/x/tr_{tag}.parquet')
    return tag, len(tr), len(cx), err
if __name__ == '__main__':
    os.makedirs(f'{S}/x', exist_ok=True)
    if sys.argv[1] == 'targets': targets(); sys.exit()
    files = sys.argv[2:]
    with Pool(int(os.environ.get('NP', 5)), initializer=init) as pool:
        for r in pool.imap_unordered(work, files): print(r, flush=True)
