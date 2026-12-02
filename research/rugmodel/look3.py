import json, os, collections
f = '/root/aiden-bot/data/decisions.jsonl'
fh = open(f, 'rb'); fh.seek(os.path.getsize(f) - 300000); fh.readline()
r = json.loads(fh.read().splitlines()[-1])
print({k: v for k, v in r.items() if k != 'f'}); print(len(r['f']), list(r['f'].keys()))
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
print('fp missing in f:', [c for c in FP if c not in r['f']])
L = [json.loads(l) for l in open('/root/aiden-bot/data-live/decisions.jsonl')]
print(collections.Counter(d['action'] for d in L))
print(collections.Counter(d['action'] for d in L if d['t0'] >= 1795737600))
