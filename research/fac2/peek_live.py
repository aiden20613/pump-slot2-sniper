import json, collections
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe'): T[t['id']] = t
X = list(T.values()); print(len(X)); print(sorted(X[-1].keys())); print({k: X[-1][k] for k in X[-1] if k not in ('sigs', 'buy', 'sale', 'fill')})
print(X[-1].get('stack'), X[-1].get('fill'))
print(collections.Counter(t['state'] for t in X))
n = 0
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    pass
d = json.loads(l); print(sorted(d.keys()))
