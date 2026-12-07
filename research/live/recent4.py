"""Recent hours, same coins/time: pure F1 vs F1+purple vs V1F alone vs V1F+purple, each with/without factory 0.2.
Scores from f1-replay (target-f1fix, models-live = what live used today), results = recorded outcomes (paper ret,
+30/-20/120 s). Tiers by each model's own margin; purple 2nd flat leg when fp agrees (impact 0.47 pt). Max 5 open ignored."""
import json, time, numpy as np
R = [json.loads(l) for l in open('/root/aiden-bot/research/live/replay_1202b.jsonl')]
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= 1796169600 - 300: O[o['mint']] = o['ret']
E = [0.0065, 0.0155, 0.0292, 0.0549]; MU = [.5, 1, 1, 1, 2]
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0
nofac = sum(1 for r in R if (r['score'] >= r['cut'] or ((r.get('f1fix') or {}).get('s') or -9) >= r['f1fix']['cut']) and not r.get('fac'))
print('picks without factory P in replay:', nofac)
def run(a, b):
    out = {}
    for lab, model, purple in (('pure F1', 'f1', 0), ('F1 + purple', 'f1', 1), ('V1F alone', 'fix', 0), ('V1F + purple', 'fix', 1)):
        for fac in (0, 1):
            ev = []
            for r in R:
                if not (a <= r['t0'] < b) or r['mint'] not in O: continue
                if model == 'f1': s, c = r['score'], r['cut']
                else: s, c = (r.get('f1fix') or {}).get('s'), r['f1fix']['cut']
                if s is None or s < c: continue
                p = (r.get('fac') or {}).get('p')
                if fac and p is not None and p >= 0.2: continue
                ret = O[r['mint']]; sz = 0.0425 * MU[int(np.searchsorted(E, s - c, 'left'))]
                v = sz * (ret + 0.006) - 0.0006
                if purple and r.get('fp_pick'): v += 0.0425 * (ret + 0.006 - 0.0047) - 0.0006
                ev.append((r['t0'], v, ret))
            ev.sort(); vs = [e[1] for e in ev]
            out[(lab, fac)] = (len(ev), sum(vs), dd(vs), np.mean([e[2] < -.4 for e in ev]) * 100 if ev else 0)
    return out
for a, b, lab in ((1796169600, 2e9, 'TODAY 2 Dec 00:00'), (1796226139, 2e9, 'since V1F went live 15:42'), (1796247222, 2e9, 'since last restart 18:53'), (time.time() - 6 * 3600, 2e9, 'last 6 h'), (time.time() - 3 * 3600, 2e9, 'last 3 h')):
    o = run(a, b)
    print(f'== {lab} (to {time.strftime("%H:%M", time.gmtime(max(r["t0"] for r in R)))} UTC)')
    for (l, f), (n, s, d, rg) in o.items():
        print(f'  {l:13s} {"+ factory 0.2" if f else "no factory   "}  coins {n:3d}  rugs {rg:3.0f}%  net {s:+.3f}  max dip {d:+.3f}')
