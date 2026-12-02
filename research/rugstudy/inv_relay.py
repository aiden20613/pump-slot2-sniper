"""Inventory of one relay hour: line types, top-level keys, a sample full create tx (compact), event discriminator counts.
usage: inv_relay.py relay-file > out"""
import sys, gzip, json, re, collections, base64
f = sys.argv[1]
cnt = collections.Counter(); disc = collections.Counter(); top = collections.Counter(); ex = None; detected = 0
RE = re.compile(rb'Program data: ([A-Za-z0-9+/=]{12,})')
with gzip.open(f, 'rb') as fh:
    for i, line in enumerate(fh):
        if i > 400000: break
        j = json.loads(line)
        m = j['raw'].get('method'); cnt[m] += 1
        for k in j: top[k] += 1
        if j.get('detected_wall_ms'): detected += 1
        if m == 'transactionNotification' and ex is None:
            ex = j
        if m == 'logsNotification':
            for p in RE.findall(line):
                try: d = base64.b64decode(p[:12] + b'=' * 0)
                except Exception: continue
                disc[d[:8].hex()] += 1
print('lines', i, dict(cnt)); print('top keys', dict(top)); print('detected(fetched late) lines', detected)
print('discriminators', disc.most_common(25))
r = ex['raw']['params']['result']; tx = r['transaction']
print('result keys', list(r)); print('tx keys', list(tx))
msg = tx['transaction']['message']; meta = tx['meta']
print('message keys', list(msg)); print('meta keys', list(meta))
print('n accountKeys', len(msg['accountKeys']), msg['accountKeys'][:3])
print('instructions', json.dumps(msg['instructions'])[:3000])
print('addressTableLookups', json.dumps(msg.get('addressTableLookups'))[:500])
print('inner', json.dumps(meta.get('innerInstructions'))[:1500])
print('logs', meta.get('logMessages')[:60])
print('fee', meta.get('fee'), 'cu', meta.get('computeUnitsConsumed'), 'pre', meta.get('preBalances')[:5], 'post', meta.get('postBalances')[:5])
print('postTok', json.dumps(meta.get('postTokenBalances'))[:1500])
print('loaded', json.dumps(meta.get('loadedAddresses'))[:300])
