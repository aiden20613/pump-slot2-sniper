"""Multi-key Helius client for the rug study: 3 free keys (never the bot's / pump-feed's), <= 3.6 req/s per key, per-key 429 back-off,
on-disk cache (sqlite, key = method+params), hard call cap. Never prints keys.
usage: import hel; hel.rpc(method, params); hel.enh(path, query)  (enhanced REST API)"""
import os, json, time, threading, urllib.request, urllib.error, sqlite3, hashlib, itertools
S = '/root/.hermes/cache/scratch/rugstudy'
KF = ['/root/aiden-viewer2/helius.key', '/root/aiden-bot/secrets/helius_free2.key', '/root/aiden-bot/secrets/helius_free3.key']
KEYS = [open(f).read().strip() for f in KF]
CAP = int(os.environ.get('CAP', '120000'))
GAP = 1 / float(os.environ.get('RATE', '3.6'))
LK = threading.Lock()
ST = dict(calls=0, r429=0, err=0, cache_hits=0, lat=[])
KS = [dict(last=0.0, block=0.0, lk=threading.Lock(), n=0) for _ in KEYS]
CF = f'{S}/calls_' + os.environ.get('CALLTAG', 'x') + '.json'
if os.path.exists(CF): ST['calls'] = json.load(open(CF)).get('calls', 0)
_db_local = threading.local()
def db():
    c = getattr(_db_local, 'c', None)
    if c is None:
        c = sqlite3.connect(f'{S}/rpc_cache.sqlite', timeout=60); c.execute('create table if not exists c (k text primary key, v text)')
        _db_local.c = c
    return c
def mask(s): 
    for k in KEYS: s = s.replace(k, '***')
    return s
_rr = itertools.count()
def _pick():
    # least-recently-used key that is not blocked
    while True:
        now = time.time(); best = None
        for i, k in enumerate(KS):
            if k['block'] > now: continue
            t = max(k['last'] + GAP, now)
            if best is None or t < best[0]: best = (t, i)
        if best is None:
            time.sleep(0.2); continue
        t, i = best; k = KS[i]
        with k['lk']:
            now = time.time()
            if k['block'] > now: continue
            w = k['last'] + GAP - now
            if w > 0: time.sleep(w)
            k['last'] = time.time(); k['n'] += 1
            return i
def _save():
    json.dump(dict(calls=ST['calls'], r429=ST['r429'], err=ST['err'], per_key=[k['n'] for k in KS]), open(CF, 'w'))
def _http(i, url, body=None):
    with LK:
        if ST['calls'] >= CAP: raise RuntimeError('call cap reached')
        ST['calls'] += 1
        if ST['calls'] % 20 == 0: _save()
    t = time.time()
    req = urllib.request.Request(url, body, {'Content-Type': 'application/json'} if body else {})
    r = urllib.request.urlopen(req, timeout=30).read()
    ST['lat'].append(time.time() - t); ST['lat'] = ST['lat'][-2000:]
    return json.loads(r)
def _cached(ck):
    r = db().execute('select v from c where k=?', (ck,)).fetchone()
    return json.loads(r[0]) if r else None
def _store(ck, v):
    c = db(); c.execute('insert or replace into c values (?,?)', (ck, json.dumps(v))); c.commit()
def rpc(method, params, cache=True):
    ck = hashlib.sha1((method + json.dumps(params, sort_keys=True)).encode()).hexdigest()
    if cache:
        v = _cached(ck)
        if v is not None: ST['cache_hits'] += 1; return v.get('r')
    for a in range(6):
        i = _pick()
        try:
            j = _http(i, 'https://mainnet.helius-rpc.com/?api-key=' + KEYS[i], json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=params)).encode())
            if 'error' in j:
                ST['err'] += 1; open(f'{S}/rpc_errors.log', 'a').write(method + ' ' + mask(json.dumps(j['error']))[:300] + '\n')
                if j['error'].get('code') in (-32015, -32009, -32007): _store(ck, dict(r=None)); return None
                if j['error'].get('code') == 429 or 'rate' in str(j['error']).lower(): KS[i]['block'] = time.time() + 3 * (a + 1)
                time.sleep(1 + a); continue
            r = j.get('result')
            if cache and r is not None: _store(ck, dict(r=r))
            return r
        except urllib.error.HTTPError as e:
            if e.code == 429:
                ST['r429'] += 1; KS[i]['block'] = time.time() + 3 * (a + 1); continue
            ST['err'] += 1; open(f'{S}/rpc_errors.log', 'a').write(method + ' HTTP ' + str(e.code) + '\n'); time.sleep(1 + a)
        except RuntimeError: raise
        except Exception as e:
            ST['err'] += 1; open(f'{S}/rpc_errors.log', 'a').write(method + ' EXC ' + mask(repr(e))[:200] + '\n'); time.sleep(1 + a)
    return None
def enh(path, query, cache=True):
    q = '&'.join(f'{k}={v}' for k, v in query.items())
    ck = hashlib.sha1(('ENH' + path + q).encode()).hexdigest()
    if cache:
        v = _cached(ck)
        if v is not None: ST['cache_hits'] += 1; return v.get('r')
    for a in range(6):
        i = _pick()
        try:
            r = _http(i, f'https://api.helius.xyz{path}?api-key={KEYS[i]}' + ('&' + q if q else ''))
            if cache: _store(ck, dict(r=r))
            return r
        except urllib.error.HTTPError as e:
            body = ''
            try: body = e.read().decode()[:200]
            except Exception: pass
            if e.code == 429:
                ST['r429'] += 1; KS[i]['block'] = time.time() + 3 * (a + 1); continue
            ST['err'] += 1; open(f'{S}/rpc_errors.log', 'a').write('ENH ' + path[:40] + ' HTTP ' + str(e.code) + ' ' + mask(body) + '\n')
            if e.code in (400, 404): return None
            time.sleep(1 + a)
        except RuntimeError: raise
        except Exception as e:
            ST['err'] += 1; open(f'{S}/rpc_errors.log', 'a').write('ENH EXC ' + mask(repr(e))[:200] + '\n'); time.sleep(1 + a)
    return None
