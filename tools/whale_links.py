#!/usr/bin/env python3
"""aiden-whale-links: the wallet-link sidecar of aiden-live-whale's WHALE_LINK=1 ('c2', research/walletlink/pit).

What it does (pm2 app aiden-whale-links, one process):
  1. INGEST: runs `aiden-live whale-replay` (the bot's own binary) over the pump-feed relay hour files (each with the
     previous hour for warm-up) and keeps, point in time, exactly what pit_bt.py used from its launch table:
       - participants: every launch's creator + slot 0-1 buyers (whale.rs Dec::parts), first-seen time per wallet
       - whales: first >= 15 SOL non-creator buy after the decision slot, <= 180 s, on any decided launch;
         a whale wallet is KNOWN from its first such buy (min ets)
     The current hour is re-read every INGEST_S (only new data matters; finished hours are read once).
  2. FETCH: each newly known whale's history (Helius getTransactionsForAddress, full txs, newest first, from
     LOOKBACK_DAYS ago, cap 20,000 txs = fetchw.py 6,000 + fetch_older.py 14,000), then every REFRESH_MIN the whales
     that whaled in the last ACTIVE_H (2) hours (only txs newer than the last fetch), and at once when a known whale whales
     again and its last fetch is > TRIGGER_REFRESH_S old. FREE keys only (secrets/helius_free2.key, helius_free3.key,
     /root/aiden-viewer2/helius.key), <= RATE req/s per key, 429 back-off + key rotation (research/walletlink/rpc.py
     rules). Keys are never printed.
  3. EDGES (= pit_bt.py): edges.py strict strong kinds (cosign, paid_by, sol_in, sol_out >= 0.05 SOL, close_in,
     rent_to, airdrop_fp) from each whale's compact txs (fetch.py compact(), copied verbatim below), first (min) tx time
     per (whale, wallet); Jito tip accounts and fixed program ids dropped; wallets that are participants AND not
     System-owned (getMultipleAccounts) are hubs and dropped.
  4. FILE: every BUILD_S writes WHALE_LINK_FILE atomically (links.rs format): whales + known time; every edge with
     at = max(tx time, whale known) and union_at = max(at, the wallet's first time as participant / known whale) or
     NEVER. The bot unions / uses an edge only strictly before a launch's create time. built_at = now, but the file is
     only rewritten while the relay ingest is healthy (else it ages and the bot stops buying after
     WHALE_LINK_MAX_AGE_MIN).

usage:
  whale_links.py run                         the sidecar (pm2)
  whale_links.py seed-hist SQLITE...         import cached histories (research hist_pit.sqlite format) into the state
  whale_links.py ingest-jsonl FILE...        import whale-replay outputs (parity / seeding)
  whale_links.py build OUT [--at T] [--mode live|bt] [--known PARQUET --parts PARQUET]   write a link file once
  whale_links.py selfcheck                   compact()/edges() copies == research/walletlink code on cached histories
env: WL_DIR (state, default /root/aiden-bot/data-whale-links), WHALE_LINK_FILE (default WL_DIR/links.bin),
     WL_BIN (aiden-live binary), FRAMES_DIR, LOOKBACK_DAYS (7 relay / 14 history), INGEST_S 60, BUILD_S 60,
     REFRESH_MIN 30, ACTIVE_H 2, TRIGGER_REFRESH_S 600, WL_RATE 2 (req/s per key), WL_NO_RPC=1 (no Helius: tests).
"""
import calendar, glob, json, os, sqlite3, struct, subprocess, sys, threading, time, traceback, urllib.error, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor

WL_DIR = os.environ.get('WL_DIR', '/root/aiden-bot/data-whale-links')
LINK_FILE = os.environ.get('WHALE_LINK_FILE', f'{WL_DIR}/links.bin')
BIN = os.environ.get('WL_BIN', '/root/aiden-bot/target-whalec2/release/aiden-live')
FRAMES = os.environ.get('FRAMES_DIR', '/root/pump-feed/data/frames')
RELAY_DAYS = float(os.environ.get('LOOKBACK_DAYS', '7'))
HIST_DAYS = float(os.environ.get('HIST_DAYS', '14'))
INGEST_S = float(os.environ.get('INGEST_S', '60'))
BUILD_S = float(os.environ.get('BUILD_S', '60'))
REFRESH_MIN = float(os.environ.get('REFRESH_MIN', '30'))
ACTIVE_H = float(os.environ.get('ACTIVE_H', '2'))  # periodic refresh only for whales that whaled lately; others refresh when they whale again
TRIGGER_REFRESH_S = float(os.environ.get('TRIGGER_REFRESH_S', '600'))
CAP = int(os.environ.get('WL_CAP', '20000'))
RATE = float(os.environ.get('WL_RATE', '2.0'))  # per key; aiden-rugrec uses free2/free3 too
NO_RPC = os.environ.get('WL_NO_RPC') == '1'
INGEST_PROCS = int(os.environ.get('WL_INGEST_PROCS', '3'))
NEVER = (1 << 63) - 1
SYSTEM = '11111111111111111111111111111111'
KEYF = ['/root/aiden-bot/secrets/helius_free2.key', '/root/aiden-bot/secrets/helius_free3.key', '/root/aiden-viewer2/helius.key']

# ---- pit_bt.py's edge rules (verbatim) ---------------------------------------------------------------------------
STR = {'cosign', 'paid_by', 'sol_in', 'sol_out', 'close_in', 'rent_to', 'airdrop_fp'}
JITO = {'96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5', 'HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe', 'Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY',
        'ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49', 'DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh', 'ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt',
        'DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL', '3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT'}
# edges.py
MIN = 0.05e9
NOTW = {'11111111111111111111111111111111', '6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P', 'pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA',
        'ComputeBudget111111111111111111111111111111', 'So11111111111111111111111111111111111111112'}


def edges(addr, txs):
    """research/walletlink/edges.py edges() (verbatim)"""
    out = []
    for t in txs:
        if t['err']: continue
        sg = t['signers']; me_sign = addr in sg; sig = t['sig']; bt = t['bt']
        if me_sign:
            for s in sg:
                if s != addr: out.append((s, 'cosign', sig, bt, None))
            if t['fp'] != addr: out.append((t['fp'], 'paid_by', sig, bt, None))
        for s, d, lam in t['sol']:
            if lam < MIN: continue
            if d == addr and s != addr: out.append((s, 'sol_in', sig, bt, lam / 1e9))
            if s == addr and d != addr: out.append((d, 'sol_out', sig, bt, lam / 1e9))
        for acc, dst, ow in t['close']:
            if dst == addr and ow and ow != addr: out.append((ow, 'close_in', sig, bt, None))
            if ow == addr and dst and dst != addr: out.append((dst, 'rent_to', sig, bt, None))
        expl = sum(l for a, b, l in t['sol'] if b == addr) - sum(l for a, b, l in t['sol'] if a == addr)
        if not me_sign and t['d'] is not None and t['d'] - expl >= MIN:
            out.append((t['fp'], 'delta_in', sig, bt, (t['d'] - expl) / 1e9))
        if t['ntok'] > 5:
            if me_sign and t['fp'] != addr: out.append((t['fp'], 'airdrop_fp', sig, bt, None))
            if not me_sign:
                srcs = {so for so, do, mint, amt, auth in t['tok'] if do == addr}
                for so in srcs:
                    if so and so != addr: out.append((so, 'airdrop_from', sig, bt, None))
        elif t['ntok']:
            for so, do, mint, amt, auth in t['tok']:
                if so == addr and do and do != addr: out.append((do, 'tok_out', sig, bt, None))
                if do == addr and so and so != addr: out.append((so, 'tok_in', sig, bt, None))
        if t['nata'] <= 3:
            for payer, wal, mint in t['ata']:
                if wal == addr and payer and payer != addr: out.append((payer, 'ata_by', sig, bt, None))
                if payer == addr and wal and wal != addr: out.append((wal, 'ata_for', sig, bt, None))
    return [o for o in out if o[0] not in NOTW]


def compact(t, addr):
    """research/walletlink/fetch.py compact() (verbatim)"""
    tr = t.get('transaction') or {}; m = tr.get('message') or {}; meta = t.get('meta') or {}
    keys = [a['pubkey'] if isinstance(a, dict) else a for a in m.get('accountKeys') or []]
    signers = [a['pubkey'] for a in m.get('accountKeys') or [] if isinstance(a, dict) and a.get('signer')]
    ins = list(m.get('instructions') or [])
    inner = []
    for ii in meta.get('innerInstructions') or []: inner += ii.get('instructions') or []
    progs = sorted({i.get('programId') for i in ins + inner if i.get('programId')})
    cb = [i.get('data') for i in ins if i.get('programId') == 'ComputeBudget111111111111111111111111111111']
    alts = [a.get('accountKey') for a in m.get('addressTableLookups') or []]
    nonce = bool(ins) and isinstance(ins[0].get('parsed'), dict) and ins[0]['parsed'].get('type') == 'advanceNonce'
    own = {}
    for b in (meta.get('preTokenBalances') or []) + (meta.get('postTokenBalances') or []):
        i = b.get('accountIndex')
        if i is not None and i < len(keys): own[keys[i]] = (b.get('owner'), b.get('mint'))
    sol, tok, close, ata = [], [], [], []
    ntok = 0
    for i in ins + inner:
        p = i.get('parsed')
        if not isinstance(p, dict): continue
        inf = p.get('info') or {}; ty = p.get('type'); pg = i.get('program')
        if pg == 'system' and ty in ('transfer', 'transferWithSeed', 'createAccount', 'createAccountWithSeed'):
            src = inf.get('source'); dst = inf.get('destination') or inf.get('newAccount'); lam = inf.get('lamports') or 0
            if src and dst and lam: sol.append([src, dst, lam])
        elif pg in ('spl-token', 'spl-token-2022') and ty in ('transfer', 'transferChecked'):
            ntok += 1
            if len(tok) < 12:
                so = own.get(inf.get('source'), (inf.get('authority') or inf.get('multisigAuthority'), None))[0]
                do, mint = own.get(inf.get('destination'), (None, inf.get('mint')))
                amt = inf.get('tokenAmount', {}).get('uiAmount') if 'tokenAmount' in inf else inf.get('amount')
                tok.append([so or inf.get('authority'), do, mint or inf.get('mint'), amt, inf.get('authority')])
        elif pg in ('spl-token', 'spl-token-2022') and ty == 'closeAccount':
            close.append([inf.get('account'), inf.get('destination'), inf.get('owner')])
        elif pg == 'spl-associated-token-account' and ty in ('create', 'createIdempotent'):
            ata.append([inf.get('source'), inf.get('wallet'), inf.get('mint')])
    d = None
    if addr in keys:
        j = keys.index(addr)
        try: d = meta['postBalances'][j] - meta['preBalances'][j]
        except Exception: d = None
    tb = []
    pre = {(b.get('owner'), b.get('mint')): float((b.get('uiTokenAmount') or {}).get('uiAmount') or 0) for b in meta.get('preTokenBalances') or [] if b.get('owner') == addr}
    post = {(b.get('owner'), b.get('mint')): float((b.get('uiTokenAmount') or {}).get('uiAmount') or 0) for b in meta.get('postTokenBalances') or [] if b.get('owner') == addr}
    for k in set(pre) | set(post):
        dv = post.get(k, 0) - pre.get(k, 0)
        if dv: tb.append([k[1], dv])
    return dict(sig=(tr.get('signatures') or [None])[0], slot=t.get('slot'), bt=t.get('blockTime'), err=meta.get('err') is not None,
                fee=meta.get('fee'), fp=keys[0] if keys else None, signers=signers, progs=progs, cb=cb, alts=alts, nonce=nonce,
                sol=sol, tok=tok, ntok=ntok, close=close[:5], nclose=len(close), ata=ata[:5], nata=len(ata), d=d, tb=tb,
                cu=meta.get('computeUnitsConsumed'), nkeys=len(keys))


def strong_first(w, txs):
    """pit_bt.py: {wallet: (first tx time, kind, sig)} of the whale's strict strong edges (dedup by sig first)."""
    seen = set(); txs = [t for t in txs if t['sig'] not in seen and not seen.add(t['sig'])]
    fe = {}
    for o, kind, sig, bt, sol in edges(w, txs):
        if kind not in STR or o == w or o in JITO or bt is None: continue
        if o not in fe or bt < fe[o][0]: fe[o] = (bt, kind, sig)
    return fe


# ---- base58 ------------------------------------------------------------------------------------------------------
_AL = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; _IX = {c: i for i, c in enumerate(_AL)}


def b58dec(s):
    n = 0
    for c in s: n = n * 58 + _IX[c]
    b = n.to_bytes(32, 'big') if n < (1 << 256) else None
    if b is None or len(s) - len(s.lstrip('1')) > 32: raise ValueError('bad key')
    return b


# ---- Helius (free keys only) -------------------------------------------------------------------------------------
class Rpc:
    def __init__(self):
        self.keys = []
        for f in KEYF:
            try:
                k = open(f).read().strip()
                if k: self.keys.append(k)
            except Exception: pass
        self.lock = threading.Lock(); self.next = [0.0] * len(self.keys); self.bad = [0.0] * len(self.keys); self.ki = 0
        self.stats = dict(calls=0, err=0, r429=0, credits_est=0)

    def _slot(self):
        while True:
            with self.lock:
                now = time.time(); best = None
                for j in range(len(self.keys)):
                    i = (self.ki + j) % len(self.keys)
                    if self.bad[i] > now: continue
                    t = max(self.next[i], now)
                    if best is None or t < best[1]: best = (i, t)
                if best is not None:
                    i, t = best; self.next[i] = t + 1.0 / RATE; self.ki = (i + 1) % len(self.keys)
            if best is None: time.sleep(0.5); continue
            d = t - time.time()
            if d > 0: time.sleep(d)
            return i

    def call(self, method, params, tries=6):
        if NO_RPC or not self.keys: return None
        body = json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=params)).encode()
        for a in range(tries):
            i = self._slot()
            try:
                req = urllib.request.Request('https://mainnet.helius-rpc.com/?api-key=' + self.keys[i], body, {'Content-Type': 'application/json'})
                self.stats['calls'] += 1
                r = json.loads(urllib.request.urlopen(req, timeout=60).read())
                if 'result' not in r:
                    self.stats['err'] += 1; time.sleep(1.0 * (a + 1)); continue
                return r['result']
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    self.stats['r429'] += 1
                    with self.lock: self.bad[i] = time.time() + 2.0 * (a + 1)
                    continue
                self.stats['err'] += 1; time.sleep(1.0 * (a + 1))
            except Exception:
                self.stats['err'] += 1; time.sleep(1.0 * (a + 1))
        return None

    def history(self, addr, gte, lt, cap=CAP):
        """fetchw.py get(): newest first in [gte, lt), cap txs -> (compact txs, complete?, calls) or None on error"""
        out = []; tok = None; n = 0
        while True:
            p = {'transactionDetails': 'full', 'sortOrder': 'desc', 'limit': 1000, 'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 1,
                 'filters': {'blockTime': {'gte': int(gte), 'lt': int(lt)}, 'tokenAccounts': 'none'}}
            if tok: p['paginationToken'] = tok
            res = self.call('getTransactionsForAddress', [addr, p]); n += 1
            if res is None: return None
            data = res.get('data') or []
            self.stats['credits_est'] += max(10, 10 * ((len(data) + 99) // 100))  # Helius: 10 per 100 full txs, min 10
            out += [compact(t, addr) for t in data]
            tok = res.get('paginationToken')
            if not tok or not data: return out, True, n
            if len(out) >= cap: return out, False, n

    def owners(self, addrs):
        out = {}
        for i in range(0, len(addrs), 100):
            ch = addrs[i:i + 100]
            v = self.call('getMultipleAccounts', [ch, {'encoding': 'base64', 'dataSlice': {'offset': 0, 'length': 0}}])
            if v is None: return out
            self.stats['credits_est'] += 1
            for a, x in zip(ch, (v or {}).get('value') or [None] * len(ch)):
                out[a] = None if x is None else x['owner']
        return out


# ---- state ---------------------------------------------------------------------------------------------------------
SCHEMA = """
create table if not exists whale (user text primary key, known integer, last_whale integer, fetched_until integer,
    fetched_at real, hist_from integer, ntx integer, busy integer, calls integer);
create table if not exists wev (mint text primary key, user text, ets integer, keyed integer);
create table if not exists edge (w text, o text, bt integer, kind text, primary key (w, o));
create table if not exists part (wallet text primary key, since integer);
create table if not exists owner (wallet text primary key, owner text, checked real);
create table if not exists relay (file text primary key, done integer, lines integer, at real);
create table if not exists kv (k text primary key, v text);
"""


def db(path=None):
    c = sqlite3.connect(path or f'{WL_DIR}/state.sqlite', timeout=120, check_same_thread=False)
    c.execute('pragma journal_mode=wal'); c.executescript(SCHEMA)
    return c


def add_edges(c, w, txs):
    fe = strong_first(w, txs)
    c.executemany('insert into edge values (?,?,?,?) on conflict(w, o) do update set bt=excluded.bt, kind=excluded.kind where excluded.bt < edge.bt',
                  [(w, o, bt, k) for o, (bt, k, _) in fe.items()])
    return len(fe)


def ingest_rows(c, rows):
    """whale-replay JSON rows -> participants (first t0) + whale events (first by slot, ets per mint)."""
    parts = {}; wev = {}
    for r in rows:
        if r.get('type') == 'dec':
            for u in r.get('parts') or []:
                t = r['t0']
                if u not in parts or t < parts[u]: parts[u] = t
        elif r.get('type') == 'whale':
            m = r['mint']; k = (r['slot'], r['ets'])
            if m not in wev or k < wev[m][0]: wev[m] = (k, r['user'], r['ets'], int(bool(r.get('keyed', True))))
    c.executemany('insert into part values (?,?) on conflict(wallet) do update set since=min(since, excluded.since)', list(parts.items()))
    old = dict(c.execute('select mint, ets from wev where mint in (%s)' % ','.join('?' * len(wev)), list(wev)).fetchall()) if wev else {}
    new_w = []
    for m, (k, u, ets, keyed) in wev.items():
        if m in old and old[m] <= ets: continue
        c.execute('insert or replace into wev values (?,?,?,?)', (m, u, ets, keyed))
        r = c.execute('select known, last_whale from whale where user=?', (u,)).fetchone()
        if r is None:
            c.execute('insert into whale (user, known, last_whale, fetched_until, fetched_at, ntx, busy, calls) values (?,?,?,0,0,0,0,0)', (u, ets, ets)); new_w.append(u)
        else:
            c.execute('update whale set known=min(known, ?), last_whale=max(last_whale, ?) where user=?', (ets, ets, u))
    c.commit()
    return len(parts), len(wev), new_w


def build(c, out, at=None, known_override=None, parts_override=None, hub=None, edge_at=None):
    """Writes the link file (links.rs format). Live: union_at = max(at, first time as participant / known whale).
    Parity only: known_override / parts_override = pit_bt.py's table-wide sets (union_at = at); edge_at(w, o, bt, known)
    replaces the activation time (fetch-delay simulation)."""
    at = int(at or time.time())
    known = known_override if known_override is not None else dict(c.execute('select user, known from whale where known < ?', (NEVER,)))
    table_wide = parts_override is not None
    if table_wide:
        # pit_bt.py: a cluster wallet joins the union-find from its edge's activation when it is a participant or a whale
        # anywhere in the table (also later ones)
        since = {u: -NEVER for u in parts_override}
        for w in known: since[w] = -NEVER
    else:
        since = dict(c.execute('select wallet, since from part'))
    if hub is None:
        hub = {w for w, o in c.execute('select wallet, owner from owner') if o is not None and o != SYSTEM}
    ws = sorted(known, key=lambda w: (known[w], w)); wi = {w: i for i, w in enumerate(ws)}
    E = []
    for w, o, bt in c.execute('select w, o, bt from edge'):
        if w not in wi or o == w or o in JITO or o in hub: continue
        a = max(bt, known[w]) if edge_at is None else edge_at(w, o, bt, known[w])
        s = since.get(o)
        k = None if table_wide else known.get(o)
        if k is not None: s = k if s is None else min(s, k)
        ua = NEVER if s is None else max(a, s)
        E.append((o, wi[w], a, ua))
    data_until = int((c.execute("select v from kv where k='data_until'").fetchone() or ['0'])[0])
    buf = bytearray(b'WLNK0001'); buf += struct.pack('<qqII', at, data_until, len(ws), len(E))
    for w in ws: buf += b58dec(w) + struct.pack('<q', int(known[w]))
    for o, i, a, ua in E:
        try: buf += b58dec(o) + struct.pack('<Iqq', i, int(a), int(ua))
        except ValueError: continue
    buf += b'END!'
    # the count must match the records written (skipped bad keys)
    n_ok = (len(buf) - 8 - 24 - 40 * len(ws) - 4) // 52
    struct.pack_into('<I', buf, 8 + 20, n_ok)
    tmp = out + '.tmp'
    with open(tmp, 'wb') as f: f.write(buf); f.flush(); os.fsync(f.fileno())
    os.rename(tmp, out)
    return dict(built_at=at, whales=len(ws), edges=n_ok, bytes=len(buf), hubs=len(hub))


# ---- relay ingest via the bot's whale-replay -----------------------------------------------------------------------
def relay_files(since_ts):
    fs = []
    for d in sorted(glob.glob(f'{FRAMES}/20??-??-??')):
        day = os.path.basename(d)
        try: t = calendar.timegm(time.strptime(day, '%Y-%m-%d'))
        except Exception: continue
        if t + 86400 < since_ts: continue
        for f in sorted(glob.glob(f'{d}/relay-??.ndjson.gz')):
            h = int(os.path.basename(f)[6:8])
            if t + (h + 1) * 3600 >= since_ts: fs.append(f)
    return fs


def replay(files, tag):
    out = f'{WL_DIR}/tmp/{tag}.jsonl'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    r = subprocess.run(['nice', '-n', '15', BIN, 'whale-replay', '--out', out] + files, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0: raise RuntimeError(f'whale-replay failed: {r.stderr[-300:]}')
    rows = [json.loads(l) for l in open(out)]
    os.remove(out)
    return rows


def ingest_relay(c, log):
    """finished hour files once (with the previous hour), the newest (still written) file every call."""
    fs = relay_files(time.time() - RELAY_DAYS * 86400)
    if not fs: raise RuntimeError(f'no relay files in {FRAMES}')
    done = {f for f, d in c.execute('select file, done from relay') if d}
    newest = fs[-1]
    todo = [(fs[i - 1] if i else None, f) for i, f in enumerate(fs) if f not in done]
    if not todo: return 0
    def job(x):
        prev, f = x
        return f, replay(([prev] if prev else []) + [f], os.path.basename(os.path.dirname(f)) + '_' + os.path.basename(f)[6:8])
    nw_all = []; n = 0
    with ThreadPoolExecutor(INGEST_PROCS) as ex:
        for f, rows in ex.map(job, todo):
            p, w, nw = ingest_rows(c, rows); nw_all += nw; n += 1
            fin = f != newest and (time.time() - os.path.getmtime(f)) > 120
            c.execute('insert or replace into relay values (?,?,?,?)', (f, int(fin), len(rows), time.time()))
            if fin: log(f'ingested {f}: {p} participants, {w} whale launches, {len(nw)} new whales')
    t = max((r[0] for r in c.execute("select max(t0) from (select since as t0 from part)")), default=0) or 0
    c.execute("insert or replace into kv values ('data_until', ?)", (str(int(t)),))
    c.execute("insert or replace into kv values ('ingest_ok', ?)", (str(time.time()),)); c.commit()
    return n


# ---- fetching --------------------------------------------------------------------------------------------------------
def fetch_whale(c, rpc, w, log, reason):
    r = c.execute('select fetched_until, known from whale where user=?', (w,)).fetchone()
    now = int(time.time())
    fu = r[0] or 0
    gte = max(fu - 120, now - int(HIST_DAYS * 86400)) if fu else now - int(HIST_DAYS * 86400)
    h = rpc.history(w, gte, now + 60)
    if h is None:
        log(f'fetch {w[:6]}… failed ({reason}); retry later'); return False
    txs, complete, calls = h
    ne = add_edges(c, w, txs)
    last = max((t['bt'] or 0 for t in txs), default=0)
    c.execute('update whale set fetched_until=?, fetched_at=?, hist_from=coalesce(hist_from, ?), ntx=ntx+?, busy=max(busy, ?), calls=calls+? where user=?',
              (max(fu, last, now - 300) if txs or fu else now - 300, time.time(), gte, len(txs), int(not complete), calls, w))
    c.commit()
    log(f'fetch {w[:6]}… ({reason}): {len(txs)} txs in {calls} calls{"" if complete else " (cap reached)"}, {ne} strong wallets')
    return True


def check_hubs(c, rpc):
    """participants that are cluster wallets and not yet owner-checked -> getMultipleAccounts (pit_bt.py hub rule)."""
    todo = [r[0] for r in c.execute('select distinct e.o from edge e join part p on p.wallet = e.o left join owner w on w.wallet = e.o where w.wallet is null')]
    if not todo or NO_RPC: return 0
    own = rpc.owners(todo)
    c.executemany('insert or replace into owner values (?,?,?)', [(a, o, time.time()) for a, o in own.items()]); c.commit()
    return len(own)


# ---- the sidecar ------------------------------------------------------------------------------------------------------
def run():
    os.makedirs(WL_DIR, exist_ok=True)
    c = db(); rpc = Rpc()
    status = dict(started=time.time(), errors=[])
    def log(m):
        print(time.strftime('%H:%M:%S ', time.gmtime()) + m, flush=True)
    def err(m):
        log('ERROR ' + m); status['errors'] = (status['errors'] + [dict(at=time.time(), msg=m)])[-20:]
    log(f'aiden-whale-links: dir {WL_DIR}, link file {LINK_FILE}, binary {BIN}, {len(rpc.keys)} free Helius keys{" (RPC OFF)" if NO_RPC else ""}')
    next_ingest = next_build = next_refresh = 0.0
    while True:
        now = time.time()
        try:
            if now >= next_ingest:
                t = time.time(); n = ingest_relay(c, log); next_ingest = time.time() + INGEST_S
                if n > 1: log(f'relay ingest: {n} files in {time.time() - t:.0f}s')
            # new whales first (never fetched), then trigger refreshes (whaled again since the last fetch), then active ones
            todo = [(w, 'new') for (w,) in c.execute('select user from whale where fetched_at = 0 order by known desc')]
            todo += [(w, 'whaled again') for (w,) in c.execute('select user from whale where fetched_at > 0 and last_whale > fetched_until and fetched_at < ?',
                                                                (now - TRIGGER_REFRESH_S,))]
            if now >= next_refresh:
                todo += [(w, 'refresh') for (w,) in c.execute('select user from whale where fetched_at > 0 and last_whale > ? and fetched_at < ?',
                                                              (now - ACTIVE_H * 3600, now - REFRESH_MIN * 60 + 30))]
                next_refresh = now + REFRESH_MIN * 60
            seen = set()
            for w, why in todo:
                if w in seen: continue
                seen.add(w)
                fetch_whale(c, rpc, w, log, why)
                if time.time() >= next_ingest: break
            check_hubs(c, rpc)
            ok_age = time.time() - float((c.execute("select v from kv where k='ingest_ok'").fetchone() or ['0'])[0])
            if time.time() >= next_build:
                if ok_age < 600:
                    b = build(c, LINK_FILE)
                    status.update(last_build=b)
                else:
                    err(f'relay ingest not healthy for {ok_age:.0f}s: link file NOT refreshed (the bot stops buying when it is too old)')
                next_build = time.time() + BUILD_S
                nw = c.execute('select count(*), sum(fetched_at = 0), sum(busy) from whale').fetchone()
                status.update(at=time.time(), whales=nw[0], unfetched=nw[1], capped=nw[2], rpc=rpc.stats, ingest_age_s=round(ok_age),
                              participants=c.execute('select count(*) from part').fetchone()[0], edges=c.execute('select count(*) from edge').fetchone()[0])
                tmp = f'{WL_DIR}/status.json.tmp'; json.dump(status, open(tmp, 'w')); os.rename(tmp, f'{WL_DIR}/status.json')
        except Exception as e:
            err(f'{e!r}'); traceback.print_exc(); time.sleep(10)
        time.sleep(2)


def seed_hist(paths):
    """histories in research hist_pit.sqlite format (addr or addr|older -> meta, zlib json compact txs) -> edges;
    fetched_until = the history's newest tx (whales known later only)."""
    c = db(); n = 0
    for p in paths:
        s = sqlite3.connect(p)
        for k, m, blob in s.execute('select addr, meta, txs from h'):
            a = k.split('|')[0]; mm = json.loads(m)
            txs = json.loads(zlib.decompress(blob))
            add_edges(c, a, txs)
            r = c.execute('select fetched_until from whale where user=?', (a,)).fetchone()
            last = mm.get('last') or 0
            if r is None:
                c.execute('insert into whale (user, known, last_whale, fetched_until, fetched_at, hist_from, ntx, busy, calls) values (?,?,?,?,?,?,?,?,0)',
                          (a, NEVER, 0, last, 0, mm.get('first'), len(txs), int(bool(mm.get('busy')))))
            else:
                c.execute('update whale set fetched_until=max(fetched_until, ?), ntx=ntx+? where user=?', (last, len(txs), a))
            n += 1
        c.commit()
    # seeded histories of wallets never seen whaling stay 'unknown' (known = NEVER) until the ingest sees them
    # fetched_at = the history's newest tx (an old seed is refreshed at once when the whale is active)
    c.execute('update whale set fetched_at = max(fetched_until, 1) where fetched_until > 0 and fetched_at = 0'); c.commit()
    print('seeded', n, 'histories; edges', c.execute('select count(*) from edge').fetchone()[0])


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'run'
    if cmd == 'run': run()
    elif cmd == 'seed-hist': seed_hist(sys.argv[2:])
    elif cmd == 'ingest-jsonl':
        c = db()
        for f in sys.argv[2:]:
            print(f, ingest_rows(c, (json.loads(l) for l in open(f)))[:2])
    elif cmd == 'build':
        c = db(); out = sys.argv[2]; a = sys.argv[3:]
        at = int(a[a.index('--at') + 1]) if '--at' in a else None
        print(build(c, out, at))
    elif cmd == 'selfcheck':
        sys.path.insert(0, '/root/aiden-bot/research/walletlink'); _a = sys.argv; sys.argv = sys.argv[:1]
        import edges as RE; sys.argv = _a
        s = sqlite3.connect('/root/.hermes/cache/scratch/walletlink/pit/hist_pit.sqlite')
        n = bad = 0
        for k, m, blob in s.execute('select addr, meta, txs from h limit 60'):
            txs = json.loads(zlib.decompress(blob)); a = k.split('|')[0]
            n += 1; bad += RE.edges(a, txs) != edges(a, txs)
        print('edges() copy vs research edges.py on', n, 'cached histories: mismatches', bad)
    else:
        print(__doc__); sys.exit(2)


if __name__ == '__main__':
    main()
