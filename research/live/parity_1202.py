"""Live vs replay parity for 2 Dec (current binary = target-stack): per F1 pick compare live decisions.jsonl with f1-replay
(score, cut, want, fp_score/fp_pick, fac P), and live trade results vs the replay/paper outcome ret."""
import json, numpy as np, time
R = {}
for l in open('/root/aiden-bot/research/live/replay_1202.jsonl'):
    d = json.loads(l); R[d['mint']] = d
S, E = 1796169600, max(d['t0'] for d in R.values())
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if S <= (d.get('t0') or 0) <= E: D[d['mint']] = d
both = [m for m in D if m in R]
print(f"2 Dec 00:00 -> {time.strftime('%H:%M', time.gmtime(E))} UTC: live decisions {len(D)}, replay decisions {len(R)}, both {len(both)}")
ds = np.array([abs(D[m]['score'] - R[m]['score']) for m in both if D[m].get('score') is not None])
print(f"F1 score |diff|: max {ds.max():.2e}, equal(<1e-9) {np.mean(ds < 1e-9)*100:.2f}%")
lp = {m for m in both if D[m].get('want')}; rp = {m for m in both if R[m]['score'] >= R[m]['cut']}
print(f"F1 picks: live {len(lp)}, replay {len(rp)}, same {len(lp & rp)}, only live {len(lp - rp)}, only replay {len(rp - lp)}")
for m in list(lp ^ rp)[:6]:
    print('  diff', D[m].get('name', '')[:16], 'live', round(D[m]['score'], 5), round(D[m]['cut'], 5), '| replay', round(R[m]['score'], 5), round(R[m]['cut'], 5))
fpd = [m for m in lp & rp if D[m].get('fp_score') is not None]
fps = np.array([abs(D[m]['fp_score'] - R[m]['fp_score']) for m in fpd])
fpa = sum((D[m]['fp_score'] >= D[m]['fp_cut_q98']) == R[m]['fp_pick'] for m in fpd)
print(f"fp on F1 picks: n {len(fpd)}, max |diff| {fps.max() if len(fps) else 0:.2e}, fp-agree decision same {fpa}/{len(fpd)}")
fac = [(D[m].get("fac_p"), (R[m].get("fac") or {}).get("p")) for m in lp & rp if D[m].get('fac_p') is not None and R[m].get('fac') is not None]
if fac:
    fd = np.array([abs(a - b) for a, b in fac]); print(f"factory P: n {len(fac)}, max |diff| {fd.max():.2e}, same side of 0.3 {sum((a >= .3) == (b >= .3) for a, b in fac)}/{len(fac)}")
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and S <= t['opened_at'] <= E + 60: T[t['id']] = t
X = [t for t in T.values() if t['state'] == 'closed' and (t.get('stack') or {}).get('leg', 1) == 1]
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= S - 300: O[o['mint']] = o
pr = [(t['ret'], O[t['mint']]['ret'], t['why'] if 'why' in t else '', O[t['mint']]['why']) for t in X if t['mint'] in O]
a = np.array([p[0] for p in pr]); b = np.array([p[1] for p in pr])
print(f"live 1st-buy results vs replay/paper outcome: n {len(pr)}, mean live {a.mean()*100:+.2f}% vs replay {b.mean()*100:+.2f}%, |diff|<=5pt {np.mean(abs(a-b)<=.05)*100:.0f}%, same exit reason {np.mean([str(p[2])[:4]==str(p[3])[:4] for p in pr])*100:.0f}%")
print(f"rugs live {np.sum(a<-.4)} vs replay {np.sum(b<-.4)}")
L2 = [t for t in T.values() if t['state'] == 'closed' and (t.get('stack') or {}).get('leg') == 2]
st = {m for m in lp & rp if R[m]['fp_pick']}
print(f"2nd buys live {len(L2)}; replay says fp-agree picks {len(st)} (cap/veto/timing can drop some)")
bad = [m for m in both if D[m].get('score') is not None and abs(D[m]['score'] - R[m]['score']) > 1e-9]
print('score diffs by time (UTC):', sorted(time.strftime('%H:%M', time.gmtime(D[m]['t0'])) for m in bad)[:3], '...', sorted(time.strftime('%H:%M', time.gmtime(D[m]['t0'])) for m in bad)[-3:], 'count', len(bad))
