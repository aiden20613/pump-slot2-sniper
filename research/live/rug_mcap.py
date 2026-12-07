"""Market cap (SOL) at our entry for live buys, by day: rugs vs others. mcap = entry_price(SOL/token, UI) * 1e9 supply."""
import json, collections, numpy as np, time
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= 1795478400: T[t['id']] = t
X = [t for t in T.values() if t['state'] in ('closed', 'failed', 'stranded') and t.get('entry_price') and (t.get('stack') or {}).get('leg', 1) == 1]
print('example entry_price', X[0]['entry_price'], X[0].get('size_sol'), X[0].get('tokens'))
D = collections.defaultdict(lambda: {'r': [], 'o': []})
for t in X:
    d = time.strftime('%m-%d', time.gmtime(t['opened_at'])); m = t['entry_price'] * 1e9
    D[d]['r' if t['ret'] < -.4 else 'o'].append(m)
print('day    rugs  mcap@entry median (p25-p75)   | others median (p25-p75)')
for d in sorted(D):
    r, o = np.array(D[d]['r']), np.array(D[d]['o'])
    f = lambda a: f"{np.median(a):5.1f} ({np.percentile(a,25):5.1f}-{np.percentile(a,75):5.1f})" if len(a) else '-'
    print(d, f"{len(r):4d}", ' ', f(r), '   |', f"{len(o):4d}", f(o))
