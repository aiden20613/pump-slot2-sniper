"""fplink relay extractor (read-only on /root/pump-feed recordings, skips *fill*; truncated gz = stop there).
One pass per relay hour file -> scratch/fplink/x/<day>_<HH>.npz with
  CT: create-tx signers   (ct_mid, ct_slot, ct_w)          one row per (create tx, signer)  [transactionNotification]
  S0: slot 0-1 trades     (s0_mid, s0_slot, s0_w, s0_sol, s0_isb)   of launch-table mints, slot <= create slot + 1
  W : buys >= 15 SOL      (w_mint_key, w_slot, w_w, w_sol)  any mint (w_mid = launch index or -1)
  MU: multi-user pump txs (mu_slot, mu_a, mu_b) star edges: first user -> each other user
wallet ids = int64 of the pubkey's first 8 bytes (little endian). mid = index into cache/L.parquet (all launch-table mints).
usage: python xl.py FILES...   (NPROC workers)"""
import sys, os, gzip, re, base64, struct, json, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
SC = '/root/aiden-bot/research/fplink'
def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')
def wid(b): return int.from_bytes(b[:8], 'little', signed=True)
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
WSOL = 'So11111111111111111111111111111111111111112'
KEYS = None
def init():
    global KEYS
    L = pd.read_parquet(f'{SC}/cache/L.parquet', columns=['mint', 'slot'])
    KEYS = {}
    for i, (m, s) in enumerate(zip(L.mint, L.slot)):
        try:
            KEYS[base64.b64encode(b58dec(m)[1:25])] = (i, int(s))
        except Exception:
            pass
def tagof(f): return f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
def work(f):
    tag = tagof(f); out = f'{SC}/x/{tag}.npz'
    if os.path.exists(out): return tag, 'skip'
    CT = []; S0 = []; W = []; MU = []; seen = set(); err = ''
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'"err":null' not in line and b'transactionNotification' not in line: continue
                if b'transactionNotification' in line and b'Instruction: Create' in line:
                    try:
                        r = json.loads(line); res = r['raw']['params']['result']; t = res['transaction']
                        if (t.get('meta') or {}).get('err') is None:
                            m = t['transaction']['message']; keys = m['accountKeys']
                            mints = {b.get('mint') for b in (t['meta'].get('postTokenBalances') or [])} - {WSOL}
                            mint = next((x for x in mints if x and x.endswith('pump')), next(iter(mints), None))
                            k = KEYS.get(base64.b64encode(b58dec(mint)[1:25])) if mint else None
                            if k is not None:
                                for kk in keys:
                                    if kk.get('signer'):
                                        CT.append((k[0], int(res['slot']), wid(b58dec(kk['pubkey']))))
                    except Exception:
                        pass
                    if b'"err":null' not in line: continue
                if b'vdt/007m' not in line: continue
                pds = RE_PD.findall(line)
                ms = RE_SLOT.search(line)
                if ms is None: continue
                slot = int(ms.group(1)); sig = None; users = []
                for p in pds:
                    k = KEYS.get(p[12:44])
                    try: raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                    except Exception: continue
                    if len(raw) < 113: continue
                    sol = struct.unpack_from('<Q', raw, 40)[0] / 1e9; isb = raw[56]
                    s0 = k is not None and slot <= k[1] + 1
                    if not (len(pds) > 1 or s0 or (isb and sol >= 15)): continue
                    if sig is None: sig = RE_SIG.search(line).group(1)
                    if (sig, p) in seen: continue
                    seen.add((sig, p))
                    u = wid(raw[57:65])
                    if len(pds) > 1 and u not in users: users.append(u)
                    if s0: S0.append((k[0], slot, u, sol, isb))
                    if isb and sol >= 15: W.append((k[0] if k is not None else -1, slot, u, sol))
                if len(users) >= 2:
                    for u in users[1:]: MU.append((slot, users[0], u))
    except (EOFError, zlib.error) as e: err = repr(e)[:60]
    except Exception as e: err = repr(e)[:200]
    def arr(rows, n, dt):
        a = np.array(rows, dtype=np.float64 if dt == 'f' else np.int64).reshape(-1, n) if rows else np.zeros((0, n))
        return a
    ct = np.array(CT, np.int64).reshape(-1, 3); mu = np.array(MU, np.int64).reshape(-1, 3)
    s0i = np.array([(a, b, c, e) for a, b, c, d, e in S0], np.int64).reshape(-1, 4); s0s = np.array([d for *_, d, e in S0], np.float64)
    wi = np.array([(a, b, c) for a, b, c, d in W], np.int64).reshape(-1, 3); ws = np.array([d for *_, d in W], np.float64)
    np.savez(out + '.tmp.npz', ct=ct, mu=mu, s0i=s0i, s0s=s0s, wi=wi, ws=ws)
    os.rename(out + '.tmp.npz', out)
    return tag, f'ct {len(ct)} s0 {len(s0i)} w {len(wi)} mu {len(mu)} {err}'
if __name__ == '__main__':
    os.makedirs(f'{SC}/x', exist_ok=True)
    with Pool(int(os.environ.get('NPROC', '7')), initializer=init) as p:
        for tag, s in p.imap_unordered(work, sys.argv[1:]): print(tag, s, flush=True)
