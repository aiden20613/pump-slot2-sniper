import json, collections
L = [json.loads(l) for l in open('/root/aiden-bot/data-live/decisions.jsonl')]
print(len(L)); print(json.dumps(L[-1])[:3000])
print(collections.Counter(tuple(sorted(d.keys())) for d in L[-500:]).most_common(3))
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    r = json.loads(l); T[r.get('id')] = r
T = list(T.values()); print(len(T)); print(json.dumps(T[-1])[:2500])
