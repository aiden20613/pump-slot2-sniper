"""Cached, rate-limited Helius access for the walletlink study (free keys only, never printed).
Keys: aiden-bot/secrets/helius_free2.key, helius_free3.key, aiden-viewer2/helius.key; <= 4 req/s per key, 429 back-off,
rotation. Cache: sqlite at scratch/walletlink/cache/rpc.sqlite (key = method+params)."""
import json, os, sqlite3, threading, time, urllib.request, urllib.error

CDIR = '/root/.hermes/cache/scratch/walletlink/cache'
os.makedirs(CDIR, exist_ok=True)
KEYF = ['/root/aiden-bot/secrets/helius_free2.key', '/root/aiden-bot/secrets/helius_free3.key', '/root/aiden-viewer2/helius.key']
KEYS = []
for f in KEYF:
    try:
        k = open(f).read().strip()
        if k: KEYS.append(k)
    except Exception:
        pass
RATE = float(os.environ.get('WL_RATE', '3.5'))  # req/s per key (this process)
_lock = threading.Lock()
_next = [0.0] * len(KEYS)
_ki = [0]
_bad = [0.0] * len(KEYS)  # key cool-down until
STATS = dict(calls=0, cached=0, err=0, r429=0)
_db_local = threading.local()


def _db():
    c = getattr(_db_local, 'c', None)
    if c is None:
        c = sqlite3.connect(f'{CDIR}/rpc.sqlite', timeout=60, check_same_thread=False)
        c.execute('pragma journal_mode=wal')
        c.execute('create table if not exists c (k text primary key, v text)')
        _db_local.c = c
    return c


def cget(k):
    r = _db().execute('select v from c where k=?', (k,)).fetchone()
    return None if r is None else json.loads(r[0])


def cput(k, v):
    for a in range(5):
        try:
            _db().execute('insert or replace into c values (?,?)', (k, json.dumps(v))); _db().commit(); return
        except sqlite3.OperationalError:
            time.sleep(0.5 * (a + 1))


def _slot():
    """pick a key and wait for its rate slot; returns key index"""
    while True:
        with _lock:
            now = time.time()
            best = None
            for j in range(len(KEYS)):
                i = (_ki[0] + j) % len(KEYS)
                if _bad[i] > now: continue
                t = max(_next[i], now)
                if best is None or t < best[1]: best = (i, t)
            if best is not None:
                i, t = best
                _next[i] = t + 1.0 / RATE
                _ki[0] = (i + 1) % len(KEYS)
        if best is None:
            time.sleep(0.5); continue
        d = t - time.time()
        if d > 0: time.sleep(d)
        return i


def _post(url_fn, body=None, tries=6):
    for a in range(tries):
        i = _slot()
        url = url_fn(KEYS[i])
        try:
            if body is None:
                req = urllib.request.Request(url)
            else:
                req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
            STATS['calls'] += 1
            return json.loads(urllib.request.urlopen(req, timeout=40).read())
        except urllib.error.HTTPError as e:
            if e.code == 429:
                STATS['r429'] += 1
                with _lock: _bad[i] = time.time() + 2.0 * (a + 1)
                continue
            STATS['err'] += 1
            time.sleep(1.0 * (a + 1))
        except Exception:
            STATS['err'] += 1
            time.sleep(1.0 * (a + 1))
    return None


def call(method, params, cache=True):
    k = method + json.dumps(params, sort_keys=True)
    if cache:
        v = cget(k)
        if v is not None:
            STATS['cached'] += 1
            return v
    r = _post(lambda key: 'https://mainnet.helius-rpc.com/?api-key=' + key, dict(jsonrpc='2.0', id=1, method=method, params=params))
    if r is None or 'result' not in r: return None
    v = r['result']
    if cache and v is not None: cput(k, v)
    return v


def tx(sig):
    return call('getTransaction', [sig, {'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 0}])


def sigs(addr, before=None, until=None, limit=1000):
    p = {'limit': limit}
    if before: p['before'] = before
    if until: p['until'] = until
    # do not cache an unbounded newest page (it changes); cache when 'before' is set
    return call('getSignaturesForAddress', [addr, p], cache=bool(before))


def enhanced(addr, **q):
    """Helius enhanced parsed history (100 tx/page). q: before, until, type, limit"""
    k = 'ENH' + addr + json.dumps(q, sort_keys=True)
    v = cget(k)
    if v is not None:
        STATS['cached'] += 1; return v
    qs = '&'.join(f'{a}={b}' for a, b in q.items())
    r = _post(lambda key: f'https://api.helius.xyz/v0/addresses/{addr}/transactions?api-key={key}' + ('&' + qs if qs else ''))
    if r is not None and q.get('before'): cput(k, r)
    return r


def accounts(addrs):
    """getMultipleAccounts (base64 dataSlice 0) -> {addr: (owner, lamports, datalen) or None}"""
    out = {}
    for i in range(0, len(addrs), 100):
        ch = addrs[i:i + 100]
        v = call('getMultipleAccounts', [ch, {'encoding': 'base64', 'dataSlice': {'offset': 0, 'length': 0}}])
        vals = (v or {}).get('value') or [None] * len(ch)
        for a, x in zip(ch, vals):
            out[a] = None if x is None else (x['owner'], x['lamports'], x.get('space'))
    return out
