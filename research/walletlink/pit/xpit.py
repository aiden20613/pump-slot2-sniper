"""Relay extractor for the point-in-time link study (read-only on pump-feed recordings).
mode A <outdir> <files..>: CreateEvents (mint, slot, name, symbol, creator, ets, sig, recv_ms) -> CR_<tag>.parquet
                           full create txs (mint, sig, slot, fee payer, signers) -> CT_<tag>.parquet
mode B <targets.parquet> <outdir> <files..>: TradeEvents of target mints in slot <= create slot + 1 -> S0_<tag>
                           every buy >= 15 SOL on any mint (mint, slot, ets, sol, vsr, user, sig) -> W_<tag>
                           every pump tx whose logs carry TradeEvents of >= 2 different users (sig, slot, users, mints) -> MU_<tag>
pool NPROC (default 5), resumable per file."""
import sys, os, gzip, re, base64, struct, json, zlib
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
RE_CR = re.compile(rb'Program data: (G3KpTd7rY3[A-Za-z0-9+/=]+)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
RE_RECV = re.compile(rb'"recv_wall_ms":(\d+)')
WSOL = 'So11111111111111111111111111111111111111112'
def rd_str(raw, o):
    n = struct.unpack_from('<I', raw, o)[0]; return raw[o + 4:o + 4 + n].decode('utf-8', 'replace'), o + 4 + n
def tagof(f): return f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
KEYS = None
def init(tf):
    global KEYS
    if tf:
        T = pd.read_parquet(tf, columns=['mid', 'mint', 'slot'])
        KEYS = {base64.b64encode(b58dec(m)[1:25]): (int(i), int(s)) for i, m, s in zip(T.mid, T.mint, T.slot)}
def work_a(args):
    f, outdir = args; tag = tagof(f); out = f'{outdir}/CR_{tag}.parquet'
    if os.path.exists(out): return tag, 'skip'
    CR = []; CT = []; err = ''; seen = set()
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'G3KpTd7rY3' in line and b'"err":null' in line and b'logsNotification' in line:
                    for p in RE_CR.findall(line):
                        try:
                            raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                            nm, o = rd_str(raw, 8); sy, o = rd_str(raw, o); _, o = rd_str(raw, o)
                            mint = b58(raw[o:o + 32]); user = b58(raw[o + 64:o + 96])
                            ets = struct.unpack_from('<q', raw, o + 128)[0] if len(raw) >= o + 136 else 0
                            if mint in seen: continue
                            seen.add(mint)
                            CR.append((mint, int(RE_SLOT.search(line).group(1)), nm, sy, user, ets, RE_SIG.search(line).group(1).decode(),
                                       int(RE_RECV.search(line).group(1)) if RE_RECV.search(line) else 0))
                        except Exception: pass
                elif b'transactionNotification' in line:
                    try:
                        r = json.loads(line); res = r['raw']['params']['result']; t = res['transaction']
                        if (t.get('meta') or {}).get('err') is not None: continue
                        m = t['transaction']['message']; keys = m['accountKeys']
                        sg = [k['pubkey'] for k in keys if k.get('signer')]
                        mints = {b.get('mint') for b in (t['meta'].get('postTokenBalances') or [])} - {WSOL}
                        mint = next((x for x in mints if x and x.endswith('pump')), next(iter(mints), None))
                        CT.append((mint, res['signature'], int(res['slot']), keys[0]['pubkey'], ','.join(sg)))
                    except Exception: pass
    except (EOFError, zlib.error) as e: err = repr(e)[:60]
    except Exception as e: err = repr(e)[:200]
    pd.DataFrame(CT, columns=['mint', 'sig', 'slot', 'fp', 'signers']).to_parquet(f'{outdir}/CT_{tag}.parquet')
    pd.DataFrame(CR, columns=['mint', 'slot', 'name', 'symbol', 'creator', 'ets', 'sig', 'recv_ms']).to_parquet(out + '.tmp'); os.rename(out + '.tmp', out)
    return tag, f'{len(CR)} cr {len(CT)} ct {err}'
def work_b(args):
    f, outdir = args; tag = tagof(f); out = f'{outdir}/S0_{tag}.parquet'
    if os.path.exists(out): return tag, 'skip'
    S0 = []; W = []; MU = []; seen = set(); err = ''
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'vdt/007m' not in line or b'"err":null' not in line: continue
                pds = RE_PD.findall(line)
                slot = int(RE_SLOT.search(line).group(1)); sig = None
                users = set(); mints = set()
                for p in pds:
                    k = KEYS.get(p[12:44])
                    raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                    if len(raw) < 113: continue
                    sol = struct.unpack_from('<Q', raw, 40)[0] / 1e9; isb = raw[56]
                    need_user = len(pds) > 1 or (k is not None and slot <= k[1] + 1) or (isb and sol >= 15)
                    if not need_user: continue
                    if sig is None: sig = RE_SIG.search(line).group(1).decode()
                    if (sig, p) in seen: continue
                    seen.add((sig, p))
                    user = b58(raw[57:89])
                    if len(pds) > 1: users.add(user); mints.add(b58(raw[8:40]))
                    if k is not None and slot <= k[1] + 1: S0.append((k[0], slot, user, sol, isb, sig))
                    if isb and sol >= 15:
                        ets = struct.unpack_from('<q', raw, 89)[0]; vsr = struct.unpack_from('<Q', raw, 97)[0] / 1e9
                        W.append((b58(raw[8:40]), slot, ets, sol, vsr, user, sig))
                if len(users) >= 2: MU.append((sig, slot, ','.join(sorted(users)), ','.join(sorted(mints))))
    except (EOFError, zlib.error) as e: err = repr(e)[:60]
    except Exception as e: err = repr(e)[:200]
    pd.DataFrame(W, columns=['mint', 'slot', 'ets', 'sol', 'vsr', 'user', 'sig']).to_parquet(f'{outdir}/W_{tag}.parquet')
    pd.DataFrame(MU, columns=['sig', 'slot', 'users', 'mints']).drop_duplicates('sig').to_parquet(f'{outdir}/MU_{tag}.parquet')
    pd.DataFrame(S0, columns=['mid', 'slot', 'user', 'sol', 'isb', 'sig']).to_parquet(out + '.tmp'); os.rename(out + '.tmp', out)
    return tag, f'{len(S0)} s0 {len(W)} w {len(MU)} mu {err}'
if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'A': tf = None; outdir = sys.argv[2]; files = sys.argv[3:]; fn = work_a
    else: tf = sys.argv[2]; outdir = sys.argv[3]; files = sys.argv[4:]; fn = work_b
    os.makedirs(outdir, exist_ok=True)
    with Pool(int(os.environ.get('NPROC', '5')), initializer=init, initargs=(tf,)) as p:
        for tag, s in p.imap_unordered(fn, [(f, outdir) for f in files]): print(tag, s, flush=True)
