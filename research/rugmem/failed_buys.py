# real live buys that failed on chain: what paper made on those coins, and the share of all live buy attempts
import json, re, collections
live = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe'): live[t.get('id') or t['mint']] = t
pap = {}
for f in ('/root/aiden-bot/data/trades.jsonl', '/root/aiden-bot/data/paused.jsonl'):
    for l in open(f):
        p = json.loads(l)
        if p.get('model') == 'fp': pap.setdefault(p['mint'], p)
F = [t for t in live.values() if t.get('state') == 'failed']
C = [t for t in live.values() if t.get('state') == 'closed']
c = collections.defaultdict(lambda: [0, 0.0, 0])
for t in F:
    code = (re.findall(r'Custom\D*(\d+)', ' '.join(t.get('buy_errors') or [])) or ['other'])[-1]
    p = pap.get(t['mint'])
    c[code][0] += 1
    if p: c[code][1] += p['ret']; c[code][2] += 1
print(f'buy attempts {len(F)+len(C)}: filled {len(C)}, failed {len(F)} ({len(F)/(len(F)+len(C))*100:.1f}%)')
for k, v in c.items():
    print(f'  error {k}: {v[0]} failed; paper on {v[2]} of them: {v[1]/max(1,v[2])*100:+.1f}%/buy avg')
pc = [pap[t['mint']]['ret'] for t in C if t['mint'] in pap]
print(f'filled coins, paper avg {sum(pc)/len(pc)*100:+.2f}%/buy (n={len(pc)})')
