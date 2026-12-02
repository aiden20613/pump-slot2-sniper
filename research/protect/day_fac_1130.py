"""Score today's (1 Dec) real live trades with the factory detector replay (target-fac f1-replay --fac-dir)."""
import json, re, sys, pandas as pd
fold = lambda s: re.sub(r'[^a-z0-9]', '', (s or '').lower())
R = {}
for l in open('/root/aiden-bot/research/protect/data/f1fac_1130.jsonl'):
    d = json.loads(l)
    if d.get('fac'): R[d['mint']] = d['fac'].get('p') if isinstance(d['fac'], dict) else d['fac']
S = pd.Timestamp('2026-11-30', tz='UTC').timestamp()
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and S <= t['opened_at'] < S + 86400: T[t['id']] = t
X = sorted([t for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')], key=lambda t: t['opened_at'])
net = lambda t: t.get('chain_net_sol', t.get('net_sol')) or 0
key = sys.argv[1] if len(sys.argv) > 1 else None
a = b = 0.0; ns = 0
for t in X:
    p = R.get(t['mint']); a += net(t)
    skip = p is not None and p >= 0.3; b += 0 if skip else net(t); ns += p is None
    if key is None or key in fold(t.get('name')):
        print(pd.Timestamp(t['opened_at'], unit='s').strftime('%H:%M:%S'), (t.get('name') or '')[:16].ljust(16), f"{t['ret']*100:+5.0f}%", f"{net(t):+.4f}", 'P', None if p is None else round(p, 2), 'SKIP' if skip else '')
sk = [t for t in X if (R.get(t['mint']) or 0) >= 0.3]
print(f"30 Nov: {len(X)} trades, actual {a:+.3f} -> with detector {b:+.3f}; skipped {len(sk)} (rugs {sum(t['ret'] < -.4 for t in sk)}, winners {sum(t['ret'] > 0 for t in sk)}); unscored {ns}")
import numpy as np
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
act = [net(t) for t in X]; wd = [0 if (R.get(t['mint']) or 0) >= 0.3 else net(t) for t in X]
print(f'max DD actual {dd(act):+.3f} -> with detector {dd(wd):+.3f}')
sk = [t for t in X if (R.get(t['mint']) or 0) >= 0.3]
print(f"skipped rugs SOL {sum(net(t) for t in sk if t['ret'] < -.4):+.3f}, skipped winners SOL {sum(net(t) for t in sk if t['ret'] > 0):+.3f}, other {sum(net(t) for t in sk if -.4 <= t['ret'] <= 0):+.3f}")
