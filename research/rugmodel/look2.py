import json, os
for f in ['/root/aiden-bot/data/decisions.jsonl', '/root/aiden-bot/data/outcomes.jsonl']:
    fh = open(f, 'rb'); fh.seek(os.path.getsize(f) - 400000); fh.readline()
    rows = [json.loads(l) for l in fh.read().splitlines()[-3:]]
    for r in rows[-2:]:
        s = json.dumps(r); print(f, len(s)); print(s[:2500]); print()
