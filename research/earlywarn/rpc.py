"""Helius RPC (viewer's free key, read-only), rate-limited (<=3.5 req/s), cached, hard call cap. Never prints the key."""
import os, json, time, threading, urllib.request, urllib.error
S = '/root/.hermes/cache/scratch/earlywarn'
KEY = open(os.environ.get('KEYFILE', '/root/aiden-viewer2/helius.key')).read().strip()
URL = 'https://mainnet.helius-rpc.com/?api-key=' + KEY
CAP = int(os.environ.get('CAP', '8000'))
LOCK = threading.Lock(); STATE = dict(calls=0, last=0.0, r429=0, err=0)
CF = os.environ.get('CALLFILE', f'{S}/calls.json')
if os.path.exists(CF): STATE['calls'] = json.load(open(CF))['calls']
MIN_GAP = 1 / 3.5
def _save():
    json.dump(dict(calls=STATE['calls'], r429=STATE['r429'], err=STATE['err']), open(CF, 'w'))
def call(method, params):
    for a in range(6):
        with LOCK:
            if STATE['calls'] >= CAP: raise RuntimeError('call cap reached')
            now = time.time(); w = STATE['last'] + MIN_GAP - now
            if w > 0: time.sleep(w)
            STATE['last'] = time.time(); STATE['calls'] += 1
            if STATE['calls'] % 5 == 0: _save()
        try:
            req = urllib.request.Request(URL, json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=params)).encode(), {'Content-Type': 'application/json'})
            j = json.loads(urllib.request.urlopen(req, timeout=30).read())
            if 'error' in j:
                open(f'{S}/errors.log', 'a').write(method + ' ' + json.dumps(j['error'])[:300] + '\n')
                STATE['err'] += 1
                if j['error'].get('code') == -32015: return None
                time.sleep(2 * (a + 1)); continue
            return j.get('result')
        except urllib.error.HTTPError as e:
            if e.code == 429:
                STATE['r429'] += 1; time.sleep(3 * (a + 1)); continue
            open(f'{S}/errors.log', 'a').write(method + ' HTTP ' + str(e.code) + '\n'); STATE['err'] += 1; time.sleep(2 * (a + 1))
        except Exception as e:
            open(f'{S}/errors.log', 'a').write(method + ' EXC ' + repr(e)[:200].replace(KEY, '***') + '\n')
            STATE['err'] += 1; time.sleep(2 * (a + 1))
    return None
