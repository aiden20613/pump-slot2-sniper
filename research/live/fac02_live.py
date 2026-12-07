"""Factory model at 0.2 on REAL trades since it was first live (1 Dec 16:12 UTC) -> now, using the live bot's own logged P.
Real legs with fac_p >= 0.2 are removed; coins the live 0.3 veto skipped (1 Dec 16:12 -> 2 Dec 10:41) with P < 0.2 can't
exist (0.3 > 0.2), so 'as traded' differs from 'no filter' only by the 0.3-vetoed coins (added back at their outcome, both legs
if purple was on and fp agreed)."""
import json, time, numpy as np
S = 1796142755; PURPLE = 1796183869; FACOFF = 1796215285
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if (d.get('t0') or 0) >= S - 60: D[d['mint']] = d
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= S - 300: O[o['mint']] = o['ret']
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= S: T[t['id']] = t
X = [t for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')]
net = lambda t: t.get('chain_net_sol', t.get('net_sol')) or 0
E = [0.0065, 0.0155, 0.0292, 0.0549]; MU = [.5, 1, 1, 1, 2]
ev = [(t['opened_at'], net(t), (D.get(t['mint']) or {}).get('fac_p'), 'real') for t in X]
for m, d in D.items():
    if 'factory model' in str(d.get('why')) and m in O:
        s1 = 0.0425 * MU[int(np.searchsorted(E, d['score'] - d['cut'], 'left'))]; r = O[m]
        v = s1 * (r + 0.006) - 0.0006
        if d['t0'] >= PURPLE and d.get('fp_score') is not None and d['fp_score'] >= d['fp_cut_q98']: v += 0.0425 * (r + 0.006 - 0.0047) - 0.0006
        ev.append((d['t0'], v, d.get('fac_p'), 'vetoed'))
ev.sort()
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0
def run(lab, keep, a=S, b=2e9):
    v = [e[1] for e in ev if a <= e[0] < b and keep(e)]
    return sum(v), dd(v), sum(1 for e in ev if a <= e[0] < b and keep(e))
print(time.strftime('now %m-%d %H:%M UTC', time.gmtime()))
for a, b, lab in ((S, 2e9, 'since 1 Dec 16:12 (all)'), (1796169600, 2e9, '2 Dec only'), (1796226139, 2e9, 'V1F live (15:42->)')):
    act = run('', lambda e: e[3] == 'real', a, b); off = run('', lambda e: True, a, b)
    f2 = run('', lambda e: (e[2] or 0) < 0.2, a, b)
    print(f"{lab:26s} actual {act[0]:+.3f} (dip {act[1]:+.3f}) | no filter {off[0]:+.3f} (dip {off[1]:+.3f}) | factory 0.2 {f2[0]:+.3f} (dip {f2[1]:+.3f}) -> saved vs actual {f2[0]-act[0]:+.3f}")
nop = sum(1 for e in ev if e[3] == 'real' and e[2] is None)
print('real legs without a logged P (kept):', nop, 'of', sum(1 for e in ev if e[3] == 'real'))
