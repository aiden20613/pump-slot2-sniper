"""Live factory-model check since it went on (1 Dec 16:12:35 UTC): bought trades vs vetoed coins' would-be results."""
import json, time, numpy as np
S = 1796142755
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if (d.get('at') or 0) >= S and d.get('want'): D[d['mint']] = d
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= S - 300: O[o['mint']] = o
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= S: T[t['id']] = t
mult = [.5, 1, 1, 1, 2]; edges = [0.0065, 0.0155, 0.0292, 0.0549]
size = lambda d: 0.0425 * mult[sum(1 for e in edges if d['score'] - d['cut'] > e)]
X = [t for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')]
net = lambda t: t.get('chain_net_sol', t.get('net_sol')) or 0
V = [d for d in D.values() if 'factory model' in str(d.get('why'))]
ev = [(t['opened_at'], net(t), 0) for t in X]
vr = []
for d in V:
    o = O.get(d['mint'])
    if o: vr.append((d, o['ret'], size(d) * (o['ret'] + 0.006) - 0.0006))
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
act = sorted(ev); wo = sorted(ev + [(d['at'], s, 1) for d, r, s in vr])
print(time.strftime('now %m-%d %H:%M UTC', time.gmtime()), f'| live {(time.time()-S)/3600:.1f} h')
print(f'bought {len(X)}: net {sum(net(t) for t in X):+.3f}, rugs {sum(t["ret"] < -.4 for t in X)}, wins {sum(t["ret"] > 0 for t in X)}, max DD {dd([e[1] for e in act]):+.3f}')
print(f'vetoed {len(V)} ({len(V)/max(len(D),1)*100:.0f}% of picks), with result {len(vr)}: would-be {sum(s for _,_,s in vr):+.3f}, rugs {sum(r < -.4 for _,r,_ in vr)}, wins {sum(r > 0 for _,r,_ in vr)}')
print(f'=> without the model: {sum(e[1] for e in wo):+.3f} (max DD {dd([e[1] for e in wo]):+.3f}); the model {"SAVED" if sum(s for _,_,s in vr) < 0 else "COST"} {abs(sum(s for _,_,s in vr)):.3f}')
for d, r, s in sorted(vr, key=lambda x: x[0]['at']):
    print(f"  {time.strftime('%H:%M', time.gmtime(d['at']))} {(d.get('name') or '')[:18]:18s} P {d['fac_p']:.2f} -> would-be {r*100:+.0f}% {s:+.4f}")
pend = [d for d in V if d['mint'] not in O]
if pend: print('pending results:', len(pend))
