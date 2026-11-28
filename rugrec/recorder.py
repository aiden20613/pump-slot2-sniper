#!/usr/bin/env python3
"""aiden-rugrec: LOG-ONLY recorder of pump.fun launch data that can't be fetched later (see README.md).

No trading, no wallet, no keys of the bot / pump-feed. Reads pump-feed's socket as one more ordinary (non-live) client,
fetches off-chain metadata + image hashes for every launch, and for every BUSY launch (>= BUSY_SOL real SOL in the curve
at the end of slot create+1) the creator's funding and the mint's early non-curve txs (transfers / ATAs / closes) through
the two free Helius keys (<= RATE req/s per key, per-key 429 back-off, bounded queues: work is dropped, never queued forever).

usage: recorder.py                 run (pm2 app aiden-rugrec)
       recorder.py --replay FILE   parse a relay-*.ndjson.gz offline (no HTTP/RPC), print launch / busy counts
"""
import base64, gzip, hashlib, heapq, io, itertools, json, os, re, shutil, socket, struct, sys, threading, time, queue
import urllib.request, urllib.error

E = os.environ.get
FEED_SOCKET = E('FEED_SOCKET', '/root/pump-feed/data/feed.sock')
OUT = E('RUGREC_OUT', '/root/aiden-bot/data-rugrec')
KEY_FILES = E('RUGREC_KEYS', '/root/aiden-bot/secrets/helius_free2.key,/root/aiden-bot/secrets/helius_free3.key').split(',')
RATE = float(E('RUGREC_RATE', '3'))            # req/s per key (hard cap)
BUSY_SOL = float(E('RUGREC_BUSY_SOL', '8'))
STATUS_S = int(E('RUGREC_STATUS_S', '600'))
DISK_WARN = int(E('RUGREC_DISK_WARN', str(2 * 1024 ** 3)))
MOVES_CAP = int(E('RUGREC_MOVES_CAP', '10'))   # RPC calls per coin for token moves (sig lists included)
MOVE_ROUNDS = (0.0, 5.0, 30.0)                 # round 1 at the slot-1 decision (~slot 2), then +5 s / +30 s after the create
META_ALL = E('RUGREC_META_ALL', '1') == '1'    # metadata for every launch (needed at create: busy is known only ~0.8 s later)
HTTP_RATE = float(E('RUGREC_HTTP_RATE', '6'))  # metadata/image requests per second, all gateways together
IMG_MAX = 2 * 1024 * 1024
IMG_KEEP = 50 * 1024
PUMP = '6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P'
PAMM = 'pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA'
TOKP = {'spl-token', 'spl-token-2022'}

try:
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = 40_000_000
    HAVE_PIL = True
except Exception:
    HAVE_PIL = False

def log(*a):
    print(time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), *a, flush=True)

# ---------------------------------------------------------------- decoding (same as research/rugstudy/rx.py)
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58enc(b):
    n = int.from_bytes(b, 'big'); out = bytearray()
    while n:
        n, r = divmod(n, 58); out.append(ALPH[r])
    pad = len(b) - len(b.lstrip(b'\0'))
    return (ALPH[0:1] * pad + bytes(reversed(out))).decode()
RE_TE = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_CE = re.compile(rb'Program data: (G3KpTd7r[A-Za-z0-9+/=]+)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
RE_RECV = re.compile(rb'"recv_us":(\d+)')
RE_STK = re.compile(rb'"Program ([1-9A-HJ-NP-Za-km-z]{32,44}) (invoke|success|failed)|"Program log: Instruction: (Transfer(?:Checked)?)"')
PUMP_B = b'6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P'; PAMM_B = b'pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA'
TOKEN_PROGS = {b'TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA', b'TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb'}
def outside_transfer(line, tokprog):
    """A token Transfer/TransferChecked made outside pump.fun's own curve transfer: a top-level token transfer, or one made by
    the same program that invoked pump (a bundler that buys and hands tokens to other wallets in one tx). Txs with pump AMM
    (multi-hop router swaps) are skipped; only the coin's own token program counts (Token-2022 coins: wSOL moves by the legacy
    program are ignored). Those curve txs are fetched as moves too (curve_xf)."""
    if PAMM_B in line: return False
    st = []; callers = set()
    for m in RE_STK.finditer(line):
        if m.group(1):
            if m.group(2) == b'invoke':
                if m.group(1) == PUMP_B and st and st[-1] != PUMP_B: callers.add(st[-1])   # pump's self-CPI (event emit) is not a caller
                st.append(m.group(1))
            elif st: st.pop()
        elif st and st[-1] == tokprog and (len(st) == 1 or (st[-2] in callers and st[-2] != PUMP_B)):
            return True
    return False
def b64d(p): return base64.b64decode(p + b'=' * (-len(p) % 4))
def rstr(d, o):
    n = struct.unpack_from('<I', d, o)[0]; return d[o + 4:o + 4 + n].decode('utf-8', 'replace'), o + 4 + n
def u64(d, o): return struct.unpack_from('<Q', d, o)[0]

# ---------------------------------------------------------------- output
def utc_day(ts): return time.strftime('%Y-%m-%d', time.gmtime(ts))
class Writer:
    def __init__(self):
        self.lk = threading.Lock(); self.fh = {}; self.rows = {}
    def write(self, name, row, ts=None):
        day = utc_day(ts if ts else time.time())
        line = json.dumps(row, separators=(',', ':'), ensure_ascii=False) + '\n'
        with self.lk:
            k = (day, name); f = self.fh.get(k)
            if f is None:
                os.makedirs(f'{OUT}/{day}', exist_ok=True)
                f = self.fh[k] = open(f'{OUT}/{day}/{name}.jsonl', 'a', buffering=1)
            f.write(line)
            self.rows[name] = self.rows.get(name, 0) + 1
    def close_before(self, day):
        with self.lk:
            for k in [k for k in self.fh if k[0] < day]:
                self.fh.pop(k).close()
W = Writer()

# ---------------------------------------------------------------- stats
class Stats:
    def __init__(self):
        self.lk = threading.Lock(); self.c = {}
    def inc(self, k, n=1):
        with self.lk: self.c[k] = self.c.get(k, 0) + n
    def snap(self):
        with self.lk: return dict(self.c)
ST = Stats()
def drop(kind, why):
    ST.inc('drop'); ST.inc(f'drop_{kind}')
    if ST.c.get(f'drop_{kind}', 0) <= 20 or ST.c.get(f'drop_{kind}', 0) % 100 == 0:
        log(f'DROP {kind}: {why} (total {ST.c.get(f"drop_{kind}")})')

# ---------------------------------------------------------------- Helius client (free keys 2+3 only)
class Rpc:
    def __init__(self, files):
        self.keys = []
        for f in files:
            k = open(f).read().strip()
            if not k: raise SystemExit(f'empty key file {f}')
            self.keys.append(dict(k=k, name=os.path.basename(f).replace('.key', ''), next=0.0, block=0.0, back=0, n=0, r429=0, err=0))
        self.lk = threading.Lock()
        self.gap = 1.0 / RATE
    def mask(self, s):
        for k in self.keys: s = s.replace(k['k'], '***')
        return s
    def _take(self, deadline):
        while True:
            with self.lk:
                now = time.time(); best = None
                for i, k in enumerate(self.keys):
                    t = max(k['next'], k['block'], now)
                    if best is None or t < best[0]: best = (t, i)
                t, i = best
                if t > deadline: return None
                if t <= now:
                    k = self.keys[i]; k['next'] = now + self.gap; k['n'] += 1
                    return i
            time.sleep(min(t - time.time(), 0.25) if t > time.time() else 0.001)
    def call(self, method, params, deadline):
        """-> (result, info) ; info = dict(t_req=epoch, lat_ms, key, ok, err). result None on failure."""
        last = None
        for attempt in range(3):
            i = self._take(deadline)
            if i is None:
                return None, dict(t_req=time.time(), ok=False, err=last or 'deadline (rate budget)')
            k = self.keys[i]; t = time.time()
            body = json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=params)).encode()
            try:
                req = urllib.request.Request('https://mainnet.helius-rpc.com/?api-key=' + k['k'], body, {'Content-Type': 'application/json'})
                with urllib.request.urlopen(req, timeout=8) as r: j = json.loads(r.read())
                lat = round((time.time() - t) * 1000, 1)
                e = j.get('error')
                if e:
                    msg = str(e.get('message', ''))[:120]
                    if e.get('code') in (429, -32429) or 'rate' in msg.lower():
                        self._r429(i); last = 'rpc 429'; continue
                    k['err'] += 1; ST.inc('rpc_err')
                    return None, dict(t_req=t, lat_ms=lat, key=k['name'], ok=False, err=self.mask(f"rpc {e.get('code')} {msg}"))
                with self.lk: k['back'] = 0
                return j.get('result'), dict(t_req=t, lat_ms=lat, key=k['name'], ok=True)
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    self._r429(i); last = 'http 429'; continue
                k['err'] += 1; ST.inc('rpc_err'); last = f'http {e.code}'
            except Exception as e:
                k['err'] += 1; ST.inc('rpc_err'); last = self.mask(type(e).__name__ + ':' + str(e)[:80])
            if time.time() > deadline: break
            time.sleep(0.3)
        return None, dict(t_req=time.time(), ok=False, err=last)
    def _r429(self, i):
        with self.lk:
            k = self.keys[i]; k['r429'] += 1; k['back'] = min(k['back'] + 1, 6)
            k['block'] = time.time() + 2 ** k['back']          # 2, 4, ... 64 s, reset by the next success
        ST.inc('r429')
RPC = None

# ---------------------------------------------------------------- per-launch state
class Coin:
    __slots__ = ('mint', 'name', 'symbol', 'uri', 'creator', 'user', 'slot', 'ts', 'recv_us', 'sig', 'feed_sigs', 'rsr1',
                 'n01', 'nb01', 'buyers01', 'dev_sol', 'sol01', 'busy', 'decided', 'rpc_seen', 'moves_calls', 'img_small',
                 'meta_done', 'day', 'until', 'feed_xf', 'tokprog')
    def __init__(self, **kw):
        for k in self.__slots__: setattr(self, k, None)
        for k, v in kw.items(): setattr(self, k, v)
LK = threading.RLock()        # guards COINS / PENDING / CREATORS / FUNDERS
COINS = {}                    # mint -> Coin while tracked (all launches until the slot-1 decision, busy ones ~35 s)
FRAG = {}                     # base64 of mint[1:25] -> mint  (TradeEvent lookup without decoding every event)
PENDING = []                  # mints waiting for the slot-1 decision, in create order
CREATORS = {}                 # creator -> [(mint, ts, busy)] over the last 24 h (from the feed / today's files)
FUNDERS = {}                  # funder -> [(creator, mint, ts)] seen by this recorder
CUR_SLOT = [0]
SEEN_TE = {}                  # (sig, idx) dedupe for trades of tracked coins (pruned)

def us_now(): return int(time.time() * 1e6)
def rel_s(c, t): return round(t - c.recv_us / 1e6, 3)

# ---------------------------------------------------------------- scheduler + work queues (bounded)
RPCQ = queue.Queue(maxsize=int(E('RUGREC_RPCQ', '60')))
HTTPQ = queue.Queue(maxsize=int(E('RUGREC_HTTPQ', '200')))
HEAP = []; HEAP_LK = threading.Condition(); SEQ = itertools.count()
def schedule(due, job):
    with HEAP_LK:
        if len(HEAP) > 5000: drop(job[0], 'scheduler full'); return
        heapq.heappush(HEAP, (due, next(SEQ), job)); HEAP_LK.notify()
def scheduler():
    while True:
        with HEAP_LK:
            while not HEAP or HEAP[0][0] > time.time():
                HEAP_LK.wait(0.05 if HEAP else 1.0)
            due, _, job = heapq.heappop(HEAP)
        try:
            if job[0] == 'meta': HTTPQ.put_nowait((job[1], job[2]))
            else: RPCQ.put_nowait((due, job))
        except queue.Full: drop(job[0], ('http' if job[0] == 'meta' else 'rpc') + ' queue full')

def rpc_worker():
    while True:
        due, job = RPCQ.get()
        try:
            if time.time() - due > 15: drop(job[0], f'stale {time.time() - due:.0f}s'); continue
            if job[0] == 'funding': do_funding(job[1], job[2])
            elif job[0] == 'moves': do_moves(job[1], job[2], job[3] if len(job) > 3 else 0)
        except Exception as e:
            ST.inc('job_exc'); log('job error', job[0], RPC.mask(repr(e))[:200])

def http_worker():
    while True:
        c, attempt = HTTPQ.get()
        try: do_meta(c, attempt)
        except Exception as e: ST.inc('job_exc'); log('meta error', repr(e)[:200])

# ---------------------------------------------------------------- metadata (plain HTTP, no keys)
IPFS = re.compile(r'/ipfs/([A-Za-z0-9]{40,70})')
HTTP_LK = threading.Lock(); HTTP_NEXT = [0.0]
def http_tick():
    with HTTP_LK:
        w = HTTP_NEXT[0] - time.time()
        HTTP_NEXT[0] = max(HTTP_NEXT[0], time.time()) + 1.0 / HTTP_RATE
    if w > 0: time.sleep(w)
def gateways(u):
    if not isinstance(u, str) or not u.startswith('http'): return []
    m = IPFS.search(u)
    if m:
        cid = m.group(1)    # ipfs.io / dweb.link answer 403 to this host (28 Nov); filebase was ~30 ms
        return ['https://pump.mypinata.cloud/ipfs/' + cid, 'https://ipfs.filebase.io/ipfs/' + cid]
    return [u]
def fetch(u, timeout, mx):
    http_tick(); t = time.time()
    req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0 (rugrec log-only)'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        b = r.read(mx + 1); ct = r.headers.get('Content-Type')
    return b, t, round((time.time() - t) * 1000, 1), ct
def dhash64(b):
    im = Image.open(io.BytesIO(b)); im.draft('L', (64, 64)); im = im.convert('L').resize((9, 8), Image.LANCZOS)
    px = im.tobytes(); v = 0
    for y in range(8):
        for x in range(8):
            v = (v << 1) | (1 if px[y * 9 + x + 1] > px[y * 9 + x] else 0)
    return '%016x' % v, Image.open(io.BytesIO(b)).size
def s(v, n=400): return v[:n] if isinstance(v, str) else (v if isinstance(v, (int, float, bool)) or v is None else str(v)[:n])
META_RETRY_S = 2.5     # a JSON that 404s/403s at create is fetched once more this long after the create (uploads can lag)
def do_meta(c, attempt=1):
    row = dict(mint=c.mint, uri=c.uri, attempt=attempt, fetches=[])
    if time.time() - c.recv_us / 1e6 > 20:
        drop('meta', 'stale'); return
    js = None
    for u in gateways(c.uri):
        try:
            b, t, lat, ct = fetch(u, 3, 300_000)
            row['fetches'].append(dict(what='json', host=u.split('/')[2], t_req_s=rel_s(c, t), lat_ms=lat, ok=True, n=len(b)))
            js = json.loads(b); break
        except Exception as e:
            row['fetches'].append(dict(what='json', host=u.split('/')[2], t_req_s=rel_s(c, time.time()), ok=False, err=(type(e).__name__ + ':' + str(e))[:80]))
    ST.inc('meta_try')
    if isinstance(js, dict):
        ST.inc('meta_ok'); row['ok'] = True
        row['keys'] = sorted(js.keys())[:40]
        for k in ('name', 'symbol', 'description', 'image', 'twitter', 'telegram', 'website', 'createdOn', 'showName'):
            if k in js: row[k] = s(js.get(k), 600 if k == 'description' else 400)
        ext = js.get('extensions') if isinstance(js.get('extensions'), dict) else {}
        for k in ('twitter', 'telegram', 'website'):
            if k not in row and k in ext: row[k] = s(ext[k])
        img = js.get('image')
        if isinstance(img, str):
            ST.inc('img_try')
            for u in gateways(img):
                try:
                    b, t, lat, ct = fetch(u, 5, IMG_MAX)
                    f = dict(what='image', host=u.split('/')[2], t_req_s=rel_s(c, t), lat_ms=lat, ok=True, n=len(b), ct=ct)
                    row['fetches'].append(f)
                    if len(b) > IMG_MAX:
                        row['img_too_big'] = True; break
                    ST.inc('img_ok')
                    row['img_sha256'] = hashlib.sha256(b).hexdigest(); row['img_bytes'] = len(b); row['img_ct'] = ct
                    if HAVE_PIL:
                        try: row['img_dhash'], row['img_wh'] = dhash64(b)
                        except Exception as e: row['img_dhash_err'] = type(e).__name__
                    if len(b) < IMG_KEEP:
                        with LK:
                            if c.busy: W.write('images', dict(mint=c.mint, sha256=row['img_sha256'], ct=ct, b64=base64.b64encode(b).decode()), c.ts)
                            elif not c.decided: c.img_small = (row['img_sha256'], ct, b)
                    break
                except Exception as e:
                    row['fetches'].append(dict(what='image', host=u.split('/')[2], t_req_s=rel_s(c, time.time()), ok=False, err=(type(e).__name__ + ':' + str(e))[:80]))
    else:
        row['ok'] = False
        if attempt == 1:
            row['retry_at_s'] = META_RETRY_S; ST.inc('meta_retry')
            schedule(c.recv_us / 1e6 + META_RETRY_S, ('meta', c, 2))
    if attempt == 2 and row['ok']: ST.inc('meta_ok_retry')
    if attempt == 2: ST.inc('meta_try', -1)       # OK % counts launches: a retry that succeeds turns that launch into OK
    row['t_done_s'] = rel_s(c, time.time())
    with LK: c.meta_done = True
    W.write('meta', row, c.ts)

# ---------------------------------------------------------------- creator funding (1 sig list + 1-2 getTransaction)
def gtx(sig, deadline):
    return RPC.call('getTransaction', [sig, {'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 1, 'commitment': 'confirmed'}], deadline)
def all_ix(tx):
    m = tx['transaction']['message']; meta = tx.get('meta') or {}
    ins = [(i, None) for i in m['instructions']]
    for ii in meta.get('innerInstructions') or []: ins += [(i, ii['index']) for i in ii['instructions']]
    return ins
FUND_RETRY = (4.0, 15.0)   # s after the create: retries while the creator shows NO confirmed history yet (fresh, funded seconds ago)
FUND_TX = 3               # getTransaction calls per traced wallet (newest prior successful txs until a SOL inflow)
DUST = 10_000_000          # inflows below 0.01 SOL (spam dust) are not taken as the funding
def trace(c, addr, dl, calls):
    """Funding of one wallet before the create: 1 signature list + up to 2 getTransaction (newest prior successful txs)."""
    out = dict(addr=addr)
    sigs, info = RPC.call('getSignaturesForAddress', [addr, {'limit': 20, 'commitment': 'confirmed'}], dl)
    info['what'] = 'sigs'; info['t_req_s'] = rel_s(c, info.pop('t_req')); calls.append(info)
    if sigs is None: return None
    prior = [x for x in sigs if x.get('slot', 0) < c.slot]
    out.update(n_sigs=len(sigs), n_prior=len(prior), prior_maybe_more=len(sigs) == 20 and len(prior) > 0,
               n_prior_failed=sum(1 for x in prior if x.get('err') is not None), fresh_le2=len(prior) <= 2 and len(sigs) < 20)
    if prior:
        bt = prior[0].get('blockTime'); out['last_tx_age_s'] = (c.ts - bt) if bt else None
        out['oldest_seen_age_s'] = (c.ts - prior[-1]['blockTime']) if prior[-1].get('blockTime') else None
    for x in [x for x in prior if x.get('err') is None][:FUND_TX]:
        tx, info = gtx(x['signature'], dl)
        info['what'] = 'tx'; info['t_req_s'] = rel_s(c, info.pop('t_req')); calls.append(info)
        if tx is None: continue
        keys = [a['pubkey'] for a in tx['transaction']['message']['accountKeys']]
        meta = tx.get('meta') or {}; pb = meta.get('preBalances') or []; qb = meta.get('postBalances') or []
        src = []
        for i, _ in all_ix(tx):
            p = i.get('parsed')
            if i.get('program') == 'system' and isinstance(p, dict) and p.get('type') in ('transfer', 'transferWithSeed', 'createAccount') \
                    and (p['info'].get('destination') or p['info'].get('newAccount')) == addr:
                src.append((p['info'].get('source'), int(p['info'].get('lamports') or 0)))
        big = [z for z in src if z[1] >= DUST]
        k = keys.index(addr) if addr in keys else None
        delta = (qb[k] - pb[k]) if k is not None and k < len(qb) else None
        how = 'system transfer'
        if not big and delta is not None and delta >= DUST and keys and keys[0] != addr:
            big = [(keys[0], delta)]; how = 'balance delta, fee payer'      # e.g. wSOL unwrap / closeAccount to the wallet
        out.setdefault('txs', []).append(dict(sig=x['signature'], slot=tx.get('slot'), bt=tx.get('blockTime'), signer=keys[0] if keys else None,
                                              delta_lamports=delta, progs=sorted({i.get('programId') for i, _ in all_ix(tx) if i.get('programId')})[:10],
                                              sources=src[:5]))
        if big:
            fu, lam = max(big, key=lambda z: z[1])
            out['funder'] = fu; out['fund_sol'] = round(sum(l for a, l in big if a == fu) / 1e9, 6)
            out['funded_s_before'] = (c.ts - tx['blockTime']) if tx.get('blockTime') else None
            out['fund_sig'] = x['signature']; out['fund_how'] = how
            break
    return out
def do_funding(c, attempt=1):
    """Creator funding. When the creator has no history and the fee payer (CreateEvent user) is another wallet (launch tools),
    the payer is traced too (row 'payer'). Retried at FUND_RETRY while nothing is visible yet at 'confirmed'."""
    dl = time.time() + 20
    row = dict(mint=c.mint, creator=c.creator, payer=c.user if c.user != c.creator else None, create_slot=c.slot, create_ts=c.ts, attempt=attempt, calls=[])
    if attempt == 1: ST.inc('fund_try')
    cr = trace(c, c.creator, dl, row['calls'])
    if cr is None:
        row['ok'] = False; row['final'] = True; W.write('funding', row, c.ts); return
    row['creator_trace'] = cr
    best = cr
    if not cr.get('funder') and cr['n_prior'] == 0 and row['payer']:
        py = trace(c, c.user, dl, row['calls'])
        if py is not None:
            row['payer_trace'] = py
            if py.get('funder'): best = py
    seen_any = cr['n_prior'] > 0 or (row.get('payer_trace') or {}).get('n_prior', 0) > 0
    if not best.get('funder') and not seen_any and attempt <= len(FUND_RETRY):
        row['retry_at_s'] = FUND_RETRY[attempt - 1]
        schedule(max(time.time(), c.recv_us / 1e6 + FUND_RETRY[attempt - 1]), ('funding', c, attempt + 1))
    for k in ('last_tx_age_s', 'n_prior', 'fresh_le2'): row['creator_' + k] = cr.get(k)
    if best.get('funder'):
        fu = best['funder']
        row.update(funder=fu, fund_sol=best['fund_sol'], funded_s_before=best['funded_s_before'], fund_sig=best['fund_sig'], fund_how=best['fund_how'],
                   funded_wallet='creator' if best is cr else 'payer')
        with LK:
            ev = [e for e in CREATORS.get(fu, []) if e[1] <= c.ts and e[0] != c.mint]
            fd = [e for e in FUNDERS.get(fu, []) if e[0] != c.creator]
            FUNDERS.setdefault(fu, []).append((c.creator, c.mint, c.ts))
        row['funder_created_before'] = len(ev)
        row['funder_busy_created_before'] = sum(1 for e in ev if e[2])
        if ev: row['funder_last_create'] = dict(mint=ev[-1][0], s_ago=c.ts - ev[-1][1], busy=ev[-1][2])
        row['funder_funded_creators_before'] = len(fd)
        ST.inc('fund_found')
    with LK:
        prev = [e for e in CREATORS.get(c.creator, []) if e[0] != c.mint and e[1] <= c.ts]
    row['creator_launches_before_24h'] = len(prev)
    row['ok'] = True
    if attempt == 1: ST.inc('fund_ok')
    row['final'] = 'retry_at_s' not in row
    row['t_done_s'] = rel_s(c, time.time())
    W.write('funding', row, c.ts)

# ---------------------------------------------------------------- token moves (non-curve txs on the mint)
def extract(tx, sig, mint):
    m = tx['transaction']['message']; keys = [a['pubkey'] for a in m['accountKeys']]
    meta = tx.get('meta') or {}
    own = {}
    for b in (meta.get('preTokenBalances') or []) + (meta.get('postTokenBalances') or []):
        if b.get('mint') == mint: own[keys[b['accountIndex']]] = b.get('owner')
    bal = {keys[b['accountIndex']]: int(b['uiTokenAmount']['amount']) for b in meta.get('postTokenBalances') or [] if b.get('mint') == mint}
    pre = {keys[b['accountIndex']]: int(b['uiTokenAmount']['amount']) for b in meta.get('preTokenBalances') or [] if b.get('mint') == mint}
    xf, closes, burns, atas, sol, progs = [], [], [], [], [], set()
    for i, outer in all_ix(tx):
        progs.add(i.get('programId')); p = i.get('parsed')
        if not isinstance(p, dict): continue
        inf = p.get('info', {}) if isinstance(p.get('info'), dict) else {}; ty = p.get('type')
        if i.get('program') == 'spl-associated-token-account' and ty in ('create', 'createIdempotent') and inf.get('mint') == mint:
            atas.append(dict(wallet=inf.get('wallet'), account=inf.get('account'), payer=inf.get('source'), idem=ty == 'createIdempotent'))
        if i.get('program') == 'system' and ty == 'transfer':
            sol.append((inf.get('source'), inf.get('destination'), inf.get('lamports')))
        if i.get('program') not in TOKP: continue
        if ty in ('transfer', 'transferChecked'):
            src, dst = inf.get('source'), inf.get('destination')
            if ty == 'transferChecked' and inf.get('mint') != mint: continue
            if ty == 'transfer' and src not in own and dst not in own: continue
            amt = int(inf.get('amount') or (inf.get('tokenAmount') or {}).get('amount') or 0)
            xf.append(dict(src=own.get(src) or src, dst=own.get(dst) or dst, src_acct=src, dst_acct=dst,
                           auth=inf.get('authority') or inf.get('multisigAuthority'), amt=amt, inner=outer is not None))
        elif ty == 'closeAccount' and inf.get('account') in own:
            closes.append(dict(owner=own.get(inf['account']), account=inf['account'], dest=inf.get('destination')))
        elif ty in ('burn', 'burnChecked') and (inf.get('mint') == mint or inf.get('account') in own):
            burns.append(int(inf.get('amount') or (inf.get('tokenAmount') or {}).get('amount') or 0))
    return dict(sig=sig, slot=tx.get('slot'), bt=tx.get('blockTime'), signer=keys[0] if keys else None,
                signers=[a['pubkey'] for a in m['accountKeys'] if a.get('signer')][:8], xf=xf[:40], atas=atas[:40], closes=closes[:40],
                burns=burns[:10], sol=sol[:12], pump=PUMP in progs, amm=PAMM in progs, progs=sorted(p for p in progs if p)[:15],
                deltas={(own.get(k) or k): bal.get(k, 0) - pre.get(k, 0) for k in set(bal) | set(pre) if bal.get(k, 0) != pre.get(k, 0)},
                fee=meta.get('fee'), err=meta.get('err'))
def do_moves(c, rnd, retry=0):
    dl = time.time() + 15
    with LK:
        left = MOVES_CAP - c.moves_calls
        rounds_after = len(MOVE_ROUNDS) - 1 - rnd
    if left < 1: drop('moves', 'per-coin cap'); return
    sigs, info = RPC.call('getSignaturesForAddress', [c.mint, {'limit': 1000, 'commitment': 'confirmed'}], dl)
    with LK: c.moves_calls += 1
    info['what'] = 'sigs'; info['t_req_s'] = rel_s(c, info.pop('t_req'))
    summ = dict(kind='round', mint=c.mint, round=rnd + 1, retry=retry, create_slot=c.slot, cur_slot=CUR_SLOT[0], call=info)
    ST.inc('moves_try')
    if sigs is None:
        summ['ok'] = False; W.write('moves', summ, c.ts); return
    with LK:
        feed = set(c.feed_sigs); seen = c.rpc_seen
        new = [x for x in sigs if x['signature'] not in seen]
        for x in sigs: seen.add(x['signature'])
    if rnd == 0 and not retry and not sigs:       # slot 2 is often before 'confirmed' shows the mint: look again 0.8 s later
        summ.update(ok=True, n_sigs=0, retry_in_s=0.8); W.write('moves', summ, c.ts); ST.inc('moves_ok')
        schedule(time.time() + 0.8, ('moves', c, 0, 1)); return
    nc = [x for x in new if x.get('err') is None and x['signature'] not in feed]
    with LK:                                      # curve txs that also hand tokens to other wallets (see outside_transfer)
        fx = [dict(signature=k, slot=v, curve_xf=True) for k, v in c.feed_xf.items() if k in seen and 'xf:' + k not in seen]
        for x in fx: seen.add('xf:' + x['signature'])
    nc.sort(key=lambda x: (x.get('slot', 0), x['signature']))
    todo = fx + nc            # known token movers first (curve txs with an outside transfer), then the rest oldest first
    budget = min(MOVES_CAP - c.moves_calls - rounds_after, 4 if rounds_after else 99)
    summ.update(ok=True, n_sigs=len(sigs), n_new=len(new), n_new_failed=sum(1 for x in new if x.get('err') is not None),
                n_new_curve=sum(1 for x in new if x['signature'] in feed), n_noncurve=len(nc), n_curve_xf=len(fx), truncated=len(sigs) >= 1000,
                max_slot_rel=max((x.get('slot', 0) for x in sigs), default=c.slot) - c.slot,
                noncurve=[[x['signature'], x.get('slot', 0) - c.slot] for x in nc[:300]],
                curve_xf=[dict(sig=x['signature'], slot_rel=x['slot'] - c.slot) for x in fx[:60]])
    got = 0
    for x in todo[:max(budget, 0)]:
        tx, info = gtx(x['signature'], dl)
        with LK: c.moves_calls += 1
        info['what'] = 'tx'; info['t_req_s'] = rel_s(c, info.pop('t_req'))
        if tx is None:
            W.write('moves', dict(kind='tx', mint=c.mint, round=rnd + 1, sig=x['signature'], ok=False, call=info), c.ts); continue
        try:
            r = extract(tx, x['signature'], c.mint)
        except Exception as e:
            r = dict(sig=x['signature'], bad=repr(e)[:200])
        r.update(kind='tx', mint=c.mint, round=rnd + 1, ok=True, call=info, slot_rel=(r.get('slot') or c.slot) - c.slot, curve_xf=bool(x.get('curve_xf')))
        W.write('moves', r, c.ts); got += 1; ST.inc('moves_tx')
        ST.inc('moves_xf', len(r.get('xf') or [])); ST.inc('moves_ata', len(r.get('atas') or [])); ST.inc('moves_close', len(r.get('closes') or []))
    summ['fetched'] = got; summ['t_done_s'] = rel_s(c, time.time())
    W.write('moves', summ, c.ts); ST.inc('moves_ok')

# ---------------------------------------------------------------- feed handling
def on_create(d, slot, sig, recv_us, line=b''):
    nm, o = rstr(d, 8); sy, o = rstr(d, o); uri, o = rstr(d, o)
    mint = d[o:o + 32]; bc = d[o + 32:o + 64]; user = d[o + 64:o + 96]; creator = d[o + 96:o + 128]
    ts = struct.unpack_from('<q', d, o + 128)[0] if len(d) >= o + 136 else int(recv_us / 1e6)
    m = b58enc(mint)
    with LK:
        if m in COINS: return
        c = Coin(mint=m, name=nm, symbol=sy, uri=uri, creator=b58enc(creator), user=b58enc(user), slot=slot, ts=ts, recv_us=recv_us,
                 sig=sig, feed_sigs={sig}, feed_xf={}, rsr1=0, n01=0, nb01=0, buyers01=set(), dev_sol=0.0, sol01=0.0, busy=False, decided=False,
                 rpc_seen=set(), moves_calls=0, meta_done=False,
                 tokprog=b'TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb' if b'TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb' in line
                 else b'TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA')
        COINS[m] = c; FRAG[base64.b64encode(mint[1:25])] = m; PENDING.append(m)
        CREATORS.setdefault(c.creator, []).append([m, ts, False])
    ST.inc('launches')
    W.write('creates', dict(mint=m, name=nm[:200], symbol=sy[:100], uri=uri[:400], creator=c.creator, user=c.user, bonding_curve=b58enc(bc),
                            slot=slot, ts=ts, recv_us=recv_us, sig=sig, token2022=c.tokprog.startswith(b'Tokenz'), tail_len=len(d) - o - 136, seen_lag_ms=round((us_now() - recv_us) / 1000, 1)), ts)
    if META_ALL:
        try: HTTPQ.put_nowait((c, 1))
        except queue.Full: drop('meta', 'http queue full')
def on_trade(d, slot, sig, idx, xf):
    m = b58enc(d[8:40])
    with LK:
        c = COINS.get(m)
        if c is None: return
        c.feed_sigs.add(sig)
        if xf is not None and sig not in c.feed_xf and xf(c.tokprog): c.feed_xf[sig] = slot; ST.inc('feed_xf')
        if (sig, idx) in SEEN_TE: return
        SEEN_TE[(sig, idx)] = time.time()
        if c.decided or slot > c.slot + 1: return
        sol = u64(d, 40) / 1e9; is_buy = d[56] == 1; user = b58enc(d[57:89])
        c.n01 += 1; c.rsr1 = u64(d, 113)          # real SOL in the curve after this trade (last one of slot <= +1 wins)
        if is_buy:
            c.nb01 += 1; c.sol01 += sol; c.buyers01.add(user)
            if user == c.creator: c.dev_sol += sol
def decide(c, why):
    c.decided = True
    busy = c.rsr1 / 1e9 >= BUSY_SOL
    c.busy = busy
    for e in CREATORS.get(c.creator, []):
        if e[0] == c.mint: e[2] = busy
    row = dict(mint=c.mint, create_slot=c.slot, at_slot=CUR_SLOT[0], why=why, rsr1_sol=round(c.rsr1 / 1e9, 4), n_trades01=c.n01, n_buys01=c.nb01,
               buy_sol01=round(c.sol01, 4), buyers01=len(c.buyers01), dev_buy_sol=round(c.dev_sol, 4), busy=busy, t_decide_s=rel_s(c, time.time()))
    W.write('slot1', row, c.ts)
    if busy:
        ST.inc('busy')
        if c.img_small:
            sh, ct, b = c.img_small; W.write('images', dict(mint=c.mint, sha256=sh, ct=ct, b64=base64.b64encode(b).decode()), c.ts)
        c.img_small = None
        now = time.time()
        schedule(now, ('funding', c, 1))
        for r, off in enumerate(MOVE_ROUNDS):
            schedule(max(now, c.recv_us / 1e6 + off) if r else now, ('moves', c, r))
        c.until = c.recv_us / 1e6 + MOVE_ROUNDS[-1] + 20
    else:
        c.img_small = None
        COINS.pop(c.mint, None)
def check_pending(now):
    with LK:
        while PENDING:
            c = COINS.get(PENDING[0])
            if c is None or c.decided: PENDING.pop(0); continue
            if CUR_SLOT[0] >= c.slot + 2: decide(c, 'slot+2 seen')
            elif now - c.recv_us / 1e6 > 2.5: decide(c, 'timeout 2.5s')
            else: break
            PENDING.pop(0)
LAGS = []
def handle_line(line):
    head = line[:400]
    mr = RE_RECV.search(head); ms = RE_SLOT.search(head); mg = RE_SIG.search(head)
    if not ms or not mg: return
    slot = int(ms.group(1)); sig = mg.group(1).decode(); recv_us = int(mr.group(1)) if mr else us_now()
    if b'transactionNotification' in head: return           # full create tx: the log line carries the same events
    if slot > CUR_SLOT[0]: CUR_SLOT[0] = slot
    ST.inc('lines')
    if len(LAGS) < 5000: LAGS.append(us_now() - recv_us)
    if b'G3KpTd7r' in line:
        for p in RE_CE.findall(line):
            try: on_create(b64d(p), slot, sig, recv_us, line)
            except Exception as e: ST.inc('bad_create')
    if b'vdt/007m' in line:
        memo = {}
        def xf(tp):
            if tp not in memo: memo[tp] = outside_transfer(line, tp)
            return memo[tp]
        for idx, p in enumerate(RE_TE.findall(line)):
            if p[12:44] not in FRAG: continue
            try:
                d = b64d(p)
                if len(d) >= 121: on_trade(d, slot, sig, idx, xf)
            except Exception: ST.inc('bad_trade')
    check_pending(recv_us / 1e6 if REPLAY else time.time())

def feed_loop():
    backoff = 1
    while True:
        try:
            sk = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); sk.connect(FEED_SOCKET)
            sk.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
            log('connected to', FEED_SOCKET, '(read-only, ordinary client)'); backoff = 1; ST.inc('connects')
            buf = b''
            while True:
                ch = sk.recv(1 << 20)
                if not ch: raise ConnectionError('EOF')
                buf += ch
                *lines, buf = buf.split(b'\n')
                for l in lines:
                    if l: handle_line(l)
                if not lines: check_pending(time.time())
        except Exception as e:
            log('feed:', repr(e)[:120], f'- reconnect in {backoff}s')
            try: sk.close()
            except Exception: pass
            time.sleep(backoff); backoff = min(backoff * 2, 30)

def ticker():                                    # decisions also fire when the feed is quiet
    while True:
        time.sleep(0.2); check_pending(time.time())

# ---------------------------------------------------------------- housekeeping + status
def du(p):
    n = 0
    for r, _, fs in os.walk(p):
        for f in fs:
            try: n += os.path.getsize(os.path.join(r, f))
            except OSError: pass
    return n
def rss_mb():
    for l in open('/proc/self/status'):
        if l.startswith('VmRSS'): return int(l.split()[1]) // 1024
def cpu_s():
    t = os.times(); return t.user + t.system
def housekeeping():
    last = time.time(); prev = ST.snap(); prevk = [k['n'] for k in RPC.keys]; prev429 = [k['r429'] for k in RPC.keys]; pcpu = cpu_s()
    while True:
        time.sleep(30)
        now = time.time()
        with LK:                                   # prune tracking / indexes
            for m in [m for m, c in COINS.items() if c.decided and c.until and now > c.until]:
                c = COINS.pop(m); FRAG.pop(base64.b64encode(base58_bytes(m)[1:25]), None)
            for m in [m for m, c in COINS.items() if not c.decided and now - c.recv_us / 1e6 > 60]:
                COINS.pop(m, None)
            live = set(COINS)
            for k in [k for k, m in FRAG.items() if m not in live]: FRAG.pop(k)
            for k in [k for k, t in SEEN_TE.items() if now - t > 60]: SEEN_TE.pop(k)
            cut = now - 86400
            for d in (CREATORS, FUNDERS):
                for k in list(d):
                    v = [e for e in d[k] if e[1 if d is CREATORS else 2] >= cut]
                    if v: d[k] = v
                    else: d.pop(k)
        today = utc_day(now)
        if time.gmtime(now).tm_hour * 60 + time.gmtime(now).tm_min >= 5:   # gzip finished days (05 min grace after 00:00 UTC)
            W.close_before(today)
            for dd in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
                if dd >= today or not os.path.isdir(f'{OUT}/{dd}'): continue
                for f in os.listdir(f'{OUT}/{dd}'):
                    if f.endswith('.jsonl'):
                        src = f'{OUT}/{dd}/{f}'
                        with open(src, 'rb') as a, gzip.open(src + '.gz.tmp', 'wb') as b: shutil.copyfileobj(a, b)
                        os.replace(src + '.gz.tmp', src + '.gz'); os.remove(src); log('gzipped', src)
        if now - last >= STATUS_S:
            cur = ST.snap(); dt = now - last
            dd = {k: cur.get(k, 0) - prev.get(k, 0) for k in set(cur) | set(prev)}
            pct = lambda a, b: f"{100 * dd.get(a, 0) / dd[b]:.0f}%" if dd.get(b) else 'n/a'
            kn = [k['n'] for k in RPC.keys]; k4 = [k['r429'] for k in RPC.keys]
            per_key = ' '.join(f"{k['name']}={(kn[i] - prevk[i]) * 60 / dt:.1f}/min" for i, k in enumerate(RPC.keys))
            lag = sorted(LAGS); LAGS.clear()
            size = du(OUT); c1 = cpu_s()
            log(f"STATUS {dt / 60:.0f}min: launches {dd.get('launches', 0)} busy {dd.get('busy', 0)} | meta OK {pct('meta_ok', 'meta_try')} "
                f"(img {pct('img_ok', 'img_try')}) | funding OK {pct('fund_ok', 'fund_try')} (funder found {pct('fund_found', 'fund_try')}) | "
                f"moves rounds OK {pct('moves_ok', 'moves_try')}, tx rows {dd.get('moves_tx', 0)} (xf {dd.get('moves_xf', 0)}, ata {dd.get('moves_ata', 0)}, "
                f"close {dd.get('moves_close', 0)}) | RPC {per_key} 429s {sum(k4) - sum(prev429)} errs {dd.get('rpc_err', 0)} | drops {dd.get('drop', 0)} | "
                f"feed lines {dd.get('lines', 0)} lag p50 {lag[len(lag) // 2] / 1000 if lag else 0:.1f}ms p99 {lag[int(len(lag) * .99)] / 1000 if lag else 0:.1f}ms | "
                f"queues rpc {RPCQ.qsize()} http {HTTPQ.qsize()} tracked {len(COINS)} | cpu {100 * (c1 - pcpu) / dt:.1f}% rss {rss_mb()}MB | disk {size / 1e6:.0f}MB")
            if size > DISK_WARN: log(f'WARNING: {OUT} is {size / 1e9:.2f} GB (> {DISK_WARN / 1e9:.1f} GB cap)')
            last, prev, prevk, prev429, pcpu = now, cur, kn, k4, c1
def base58_bytes(s):
    n = 0
    for ch in s.encode(): n = n * 58 + ALPH.index(ch)
    full = n.to_bytes((n.bit_length() + 7) // 8, 'big') if n else b''
    return b'\0' * (len(s) - len(s.lstrip('1'))) + full

def warm_index():
    """Creators of the last 24 h from this recorder's own files (so 'funder created an earlier launch' survives restarts)."""
    n = 0; busy = {}
    for day in (utc_day(time.time() - 86400), utc_day(time.time())):
        for name in ('slot1', 'creates'):
            for p in (f'{OUT}/{day}/{name}.jsonl', f'{OUT}/{day}/{name}.jsonl.gz'):
                if not os.path.exists(p): continue
                op = gzip.open if p.endswith('.gz') else open
                try:
                    with op(p, 'rt') as f:
                        for l in f:
                            try: j = json.loads(l)
                            except Exception: continue
                            if name == 'slot1': busy[j['mint']] = j.get('busy', False)
                            elif time.time() - j['ts'] < 86400:
                                CREATORS.setdefault(j['creator'], []).append([j['mint'], j['ts'], busy.get(j['mint'], False)]); n += 1
                except (EOFError, OSError): pass
    log(f'creator index warmed with {n} launches of the last 24 h from {OUT}')

REPLAY = False
def main():
    global RPC, REPLAY
    if len(sys.argv) > 2 and sys.argv[1] == '--replay':
        REPLAY = True; os.environ['X'] = '1'
        global W
        class NoW:
            rows = {}
            def write(self, name, row, ts=None): self.rows[name] = self.rows.get(name, 0) + 1
        W = NoW()
        global schedule
        schedule = lambda due, job: None
        t = time.time()
        try:
            with gzip.open(sys.argv[2], 'rb') as f:
                for l in f: handle_line(l.rstrip(b'\n'))
        except EOFError: pass
        check_pending(1e12)
        print(dict(ST.snap(), rows=W.rows, secs=round(time.time() - t, 1)))
        return
    if not HAVE_PIL: log('Pillow not available: images get sha256 only (no dHash)')
    RPC = Rpc(KEY_FILES)
    log(f'aiden-rugrec start: LOG-ONLY, out {OUT}, keys {[k["name"] for k in RPC.keys]} at <= {RATE}/s each, busy >= {BUSY_SOL} SOL '
        f'at slot+1, moves cap {MOVES_CAP} calls/coin, meta for {"every launch" if META_ALL else "none"}, dHash {"on" if HAVE_PIL else "OFF"}')
    os.makedirs(OUT, exist_ok=True)
    warm_index()
    for fn, n in ((scheduler, 1), (rpc_worker, 4), (http_worker, 4), (housekeeping, 1), (ticker, 1)):
        for _ in range(n): threading.Thread(target=fn, daemon=True).start()
    feed_loop()

if __name__ == '__main__':
    import signal
    def bye(sig, frm):
        log(f'stopping on signal {sig}: rows written {W.rows if hasattr(W, "rows") else {}}'); os._exit(0)
    signal.signal(signal.SIGINT, bye); signal.signal(signal.SIGTERM, bye)
    main()
