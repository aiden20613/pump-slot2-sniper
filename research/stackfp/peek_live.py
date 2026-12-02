"""Inspect live data fields over time (read-only)."""
import json, collections, datetime as dt
S = 1795478400 + 3 * 3600 + 46 * 60  # 24 Nov 03:46 UTC? (printed below)
print('S =', dt.datetime.fromtimestamp(1795478400, dt.UTC))
first = {}; n = collections.Counter()
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    t = d.get('at') or d.get('t0')
    for k in ('fac_p', 'fp_score', 'fp_cut_q98', 'rug_p'):
        if d.get(k) is not None and k not in first: first[k] = (t, d.get('action'))
    n[d.get('action')] += 1
print({k: (dt.datetime.fromtimestamp(v[0], dt.UTC).isoformat(), v[1]) for k, v in first.items()}); print(n.most_common(12))
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe'): T[t['id']] = t
ts = sorted(t['opened_at'] for t in T.values())
print(len(T), dt.datetime.fromtimestamp(ts[0], dt.UTC), dt.datetime.fromtimestamp(ts[-1], dt.UTC))
print(collections.Counter(t['state'] for t in T.values()))
print(collections.Counter((t.get('model'), t.get('rule')) for t in T.values()))
x = [t for t in T.values() if t['state'] == 'closed'][-1]
print({k: x[k] for k in ('size_sol', 'ret', 'chain_net_sol', 'net_sol')}, x['fill'].get('cost_sol'), x['sale'].get('proceeds_sol'), x['buy'].get('curve'))
