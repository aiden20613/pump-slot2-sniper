"""Our live bot's daily P&L from data-live/trades.jsonl (chain-based net per trade, last row per id, by open day UTC) + transfers.jsonl."""
import json, collections, datetime as dt
S = 1795478400
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t.get('opened_at', 0) >= S: T[t['id']] = t
D = collections.defaultdict(lambda: [0.0, 0])
for t in T.values():
    if t['state'] not in ('closed', 'failed', 'stranded'): continue
    d = dt.datetime.utcfromtimestamp(t['opened_at']).strftime('%m-%d')
    D[d][0] += t.get('chain_net_sol', t.get('net_sol')) or 0; D[d][1] += 1
X = collections.defaultdict(float)
try:
    for l in open('/root/aiden-bot/data-live/transfers.jsonl'):
        r = json.loads(l); ts = r.get('ts') or r.get('time') or 0
        if ts >= S: X[dt.datetime.utcfromtimestamp(ts).strftime('%m-%d')] += r.get('sol', 0)
except FileNotFoundError: pass
for d in sorted(D): print(f'aiden {d}: trading {D[d][0]:+.3f}  trades {D[d][1]}  transfers {X.get(d, 0):+.3f}')
