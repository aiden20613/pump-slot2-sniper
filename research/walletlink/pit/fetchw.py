"""Fetch whale-wallet histories for the point-in-time study (Helius getTransactionsForAddress, free keys via ../rpc.py,
cached). Newest first (sortOrder desc) inside [23 Nov 00:00, LT), cap CAP txs, so the days of the backtest are covered
even for busy wallets. Reuses the earlier study's complete (non-capped) whale histories from cache/hist.sqlite.
usage: fetchw.py <addr file> ; out: scratch/walletlink/pit/hist_pit.sqlite, prints call stats."""
import sys, os, json, zlib, sqlite3, time, threading
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, '/root/aiden-bot/research/walletlink')
_a = sys.argv; sys.argv = sys.argv[:1]
import rpc, fetch
sys.argv = _a
S = '/root/.hermes/cache/scratch/walletlink'
GTE = 1795305600            # 2026-11-23 00:00 UTC
LT = int(os.environ.get('LT', '1796529600'))  # 2026-12-06 04:00 UTC
CAP = int(os.environ.get('CAP', '6000'))
MAXCALLS = int(os.environ.get('MAXCALLS', '3000'))
_l = threading.local()
def db():
    c = getattr(_l, 'c', None)
    if c is None:
        c = sqlite3.connect(f'{S}/pit/hist_pit.sqlite', timeout=120, check_same_thread=False)
        c.execute('pragma journal_mode=wal'); c.execute('create table if not exists h (addr text primary key, meta text, txs blob)')
        _l.c = c
    return c
old = sqlite3.connect(f'{S}/cache/hist.sqlite', check_same_thread=False)
OLD = {}
for k, m in old.execute('select k, meta from h'):
    a = k.split('|')[0]; mm = json.loads(m)
    if k.endswith('|20000|none') and not mm.get('busy') and not mm.get('err'): OLD[a] = k
lock = threading.Lock(); calls = [0]
def get(addr, lt=None, key=None):
    lt = lt or LT; key = key or addr
    r = db().execute('select meta from h where addr=?', (key,)).fetchone()
    if r: return addr, json.loads(r[0]), 'cached'
    if addr in OLD and key == addr:
        with lock: m, blob = old.execute('select meta, txs from h where k=?', (OLD[addr],)).fetchone()
        mm = json.loads(m); mm['src'] = 'old'
        db().execute('insert or replace into h values (?,?,?)', (addr, json.dumps(mm), blob)); db().commit()
        return addr, mm, 'old'
    out = []; tok = None; n = 0; full = False; err = False
    while True:
        with lock:
            if calls[0] >= MAXCALLS: err = True; break
            calls[0] += 1
        p = {'transactionDetails': 'full', 'sortOrder': 'desc', 'limit': 1000, 'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 1,
             'filters': {'blockTime': {'gte': GTE, 'lt': lt}, 'tokenAccounts': 'none'}}
        if tok: p['paginationToken'] = tok
        res = rpc.call('getTransactionsForAddress', [addr, p], cache=False); n += 1
        if res is None: err = True; break
        data = res.get('data') or []
        out += [fetch.compact(t, addr) for t in data]
        tok = res.get('paginationToken')
        if not tok or not data: full = True; break
        if len(out) >= CAP: break
    meta = dict(addr=addr, n=len(out), busy=not full, err=err, calls=n, src='desc',
                first=min((t['bt'] or 0 for t in out), default=None), last=max((t['bt'] or 0 for t in out), default=None))
    if not err:
        db().execute('insert or replace into h values (?,?,?)', (key, json.dumps(meta), zlib.compress(json.dumps(out).encode()))); db().commit()
    return addr, meta, 'fetched'
if __name__ == '__main__':
    addrs = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    t0 = time.time()
    with ThreadPoolExecutor(9) as ex:
        for i, (a, m, how) in enumerate(ex.map(get, addrs)):
            print(i, a[:8], how, m.get('n'), 'busy' if m.get('busy') else '', 'ERR' if m.get('err') else '', m.get('calls'), flush=True)
    print('done', len(addrs), 'calls this run', calls[0], rpc.STATS, f'{time.time()-t0:.0f}s')
