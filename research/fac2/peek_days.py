import json, collections, time
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l); T[t['id']] = t
c = collections.Counter()
for t in T.values():
    c[(time.strftime('%m-%d', time.gmtime(t['opened_at'])), bool(t.get('dry')), bool(t.get('probe')))] += 1
for k in sorted(c): print(k, c[k])
