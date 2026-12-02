import json, numpy as np
S, E = 1795824000, 1795910400   # 28 Nov UTC
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if S <= d.get('t0', 0) < E and d.get('want'): D[d['mint']] = d
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and S <= t['opened_at'] < E: T[t['id']] = t
X = sorted([t for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')], key=lambda t: t['opened_at'])
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
net = [t.get('net_sol') or 0 for t in X]
rp = lambda t: (D.get(t['mint']) or {}).get('rug_p')
print(f"28 Nov: {len(X)} trades, net {sum(net):+.3f}, DD {dd(net):+.3f}, rugs {sum((t.get('ret') or 0) < -.4 for t in X)}, missing rug_p {sum(rp(t) is None for t in X)}")
for thr in (0.2, 0.3, 0.4, 0.5):
    k = [t for t in X if (rp(t) or 0) < thr]; s = [t for t in X if (rp(t) or 0) >= thr]
    v = [t.get('net_sol') or 0 for t in k]
    print(f"veto {thr}: net {sum(v):+.3f}, DD {dd(v):+.3f}, skipped {len(s)} (rugs {sum((t.get('ret') or 0) < -.4 for t in s)}, wins {sum((t.get('ret') or 0) > 0 for t in s)}, their net {sum((t.get('net_sol') or 0) for t in s):+.3f})")
import collections, re
f = lambda n: re.sub(r'[^a-z0-9]', '', (n or '').lower())
c = collections.Counter(f(t.get('name')) for t in X if (t.get('ret') or 0) < -.4)
print('repeat rug names', c.most_common(6))
h = collections.defaultdict(lambda: [0, 0, 0.0])
for t in X:
    k = time_h = int((t['opened_at'] - S) // 3600); h[k][0] += 1; h[k][1] += (t.get('ret') or 0) < -.4; h[k][2] += t.get('net_sol') or 0
print('by hour (n, rugs, SOL):', {k: (a, b, round(c, 3)) for k, (a, b, c) in sorted(h.items())})
