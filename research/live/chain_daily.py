"""Daily wallet P&L from the chain (UTC days), split into trading vs transfers.
    python chain_daily.py START_EPOCH WALLETS.json OUT.json
WALLETS.json: list of addresses (or {name: [addresses]}). Uses the VIEWER's free Helius key only (never the bot's / pump-feed's),
<= 4 req/s, 429 back-off. trading = tx touches pump / pump AMM / Jupiter / Raydium / Meteora / OKX / Photon-like routers; else transfer.
Per tx: our SOL change = post - pre lamports of the wallet's account index (fees included)."""
import json, sys, time, urllib.request, collections, datetime as dt
KEY = open('/root/aiden-viewer2/helius.key').read().strip()
URL = 'https://mainnet.helius-rpc.com/?api-key=' + KEY
TRADE_PROGS = {'6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P', 'pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA',
               'JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4', '675kPX9MHTjS2zt1qfr1NYHuzeLXfQM9H24wFSUt1Mp8',
               'CAMMCzo5YL8w4VFF8KVHrK22GGUsp5VTaW7grrKgrWqK', 'LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo',
               'cpamdpZCGKUy5JxQXB4dcpGPiikHawvSWAd6mEn1sGG', 'proVF4pMXVaYqmy4NjniPh4pqKNfMmsihgd4wdkCX3u',
               'pfeeUxB6jkeY1Hxd7CsFCAjcbHA9rWtchMGdZ6VojVZ', 'DF1ow4tspfHX9JwWJsAb9epbkA8hmpSEAtxXy1V27QBH'}
_last = [0.0]
def rpc(body):
    for k in range(8):
        d = 0.26 - (time.time() - _last[0])
        if d > 0: time.sleep(d)
        _last[0] = time.time()
        try:
            r = urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {'content-type': 'application/json'}), timeout=30)
            return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 429: time.sleep(2 * (k + 1)); continue
            raise RuntimeError(f'http {e.code}')
        except Exception:
            time.sleep(2 * (k + 1))
    raise RuntimeError('rpc failed')
def sigs(addr, start):
    out, before = [], None
    while True:
        p = {'limit': 1000}
        if before: p['before'] = before
        res = rpc({'jsonrpc': '2.0', 'id': 1, 'method': 'getSignaturesForAddress', 'params': [addr, p]}).get('result') or []
        for s in res:
            if (s.get('blockTime') or 0) < start: return out
            out.append(s)
        if len(res) < 1000: return out
        before = res[-1]['signature']
def main():
    start, wf, outf = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    W = json.load(open(wf)); W = W if isinstance(W, dict) else {'all': W}
    try: cache = json.load(open(outf + '.cache'))
    except Exception: cache = {}
    res = {}
    for name, addrs in W.items():
        day = collections.defaultdict(lambda: [0.0, 0.0, 0])
        for a in addrs:
            ss = [s for s in sigs(a, start)]
            todo = [s['signature'] for s in ss if f"{a}:{s['signature']}" not in cache]
            print(f'{name} {a[:8]}: {len(ss)} sigs ({len(todo)} new)', flush=True)
            for i in range(0, len(todo), 20):
                batch = [{'jsonrpc': '2.0', 'id': j, 'method': 'getTransaction', 'params': [sg, {'encoding': 'json', 'maxSupportedTransactionVersion': 1}]} for j, sg in enumerate(todo[i:i + 20])]
                for _ in range(len(batch) - 1): time.sleep(0.25)   # count a batch of n as n requests
                rr = rpc(batch); rr = rr if isinstance(rr, list) else [rr]
                for r in rr:
                    sg = todo[i + r['id']]; tx = r.get('result')
                    if not tx: continue
                    m = tx['transaction']['message']; keys = list(m['accountKeys']) + (tx['meta'].get('loadedAddresses') or {}).get('writable', []) + (tx['meta'].get('loadedAddresses') or {}).get('readonly', [])
                    if a not in keys: continue
                    ix = keys.index(a); delta = (tx['meta']['postBalances'][ix] - tx['meta']['preBalances'][ix]) / 1e9
                    trade = bool(TRADE_PROGS & set(keys))
                    cache[f'{a}:{sg}'] = [tx['blockTime'], delta, trade, tx['meta'].get('err') is not None]
                if i % 400 == 0: json.dump(cache, open(outf + '.cache', 'w'))
            json.dump(cache, open(outf + '.cache', 'w'))
            for k, v in cache.items():
                if not k.startswith(a + ':') or v[0] < start: continue
                d = dt.datetime.utcfromtimestamp(v[0]).strftime('%m-%d')
                day[d][0 if v[2] else 1] += v[1]; day[d][2] += 1
        res[name] = {d: dict(trading=round(x[0], 4), transfers=round(x[1], 4), txs=x[2]) for d, x in sorted(day.items())}
    json.dump(res, open(outf, 'w'), indent=1)
    for name, dd in res.items():
        for d, x in dd.items(): print(f"{name:10s} {d}: trading {x['trading']:+.3f}   transfers {x['transfers']:+.3f}   txs {x['txs']}")
main()
