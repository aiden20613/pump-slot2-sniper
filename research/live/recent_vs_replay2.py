import json, sys
sys.argv = ['x']
exec(open('/root/aiden-bot/research/live/recent_vs_replay.py').read().split("print('=== V1F live")[0])
L = [t for t in trades('data-live') if (t.get('stack') or {}).get('leg') != 2]
stats([t for t in L if 1796226139 <= t['opened_at'] < 1796256000], '12-02 after V1F on')
stats([t for t in L if t['opened_at'] >= 1796226139], 'since V1F on (all)')
F = trades('data-live-fp'); lm = {t['mint'] for t in F}
T = {}
for l in open(B + 'data-live-fp/trades.jsonl'):
    t = json.loads(l); T[t['id']] = t
P = {}
for l in open(B + 'data/trades.jsonl'):
    t = json.loads(l)
    if t.get('model') == 'fp' and t.get('net_sol') is not None: P[t['mint']] = t
t0 = min(t['opened_at'] for t in F)
for m, p in P.items():
    if p['ts'] >= t0 - 2 and m not in lm:
        lt = [t for t in T.values() if t['mint'] == m]
        print(m[:8], 'paper ret', round(p['ret'], 3), 'live:', [(t.get('state'), t.get('dry'), str(t.get('error') or t.get('fail') or t.get('why'))[:80]) for t in lt])
