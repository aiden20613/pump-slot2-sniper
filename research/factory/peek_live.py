import json, collections
rows = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    r = json.loads(l); rows[r['id']] = r
R = [r for r in rows.values() if r.get('dry') is False and not r.get('probe')]
print(len(rows), len(R))
print(sorted(R[-1].keys()))
print({k: R[-1][k] for k in ('model', 'size_sol', 'state', 'opened_at', 'ret', 'name', 'net_sol', 'chain_net_sol', 'reason') if k in R[-1]})
print(collections.Counter(r.get('state') for r in R))
print(collections.Counter(round(r.get('size_sol') or 0, 4) for r in R if (r.get('opened_at') or 0) >= 1795967999 - 86400 * 5).most_common(12))
print(max(r.get('opened_at') or 0 for r in R))
