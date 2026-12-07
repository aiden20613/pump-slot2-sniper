"""Live V1F (aiden-live) and live FP (aiden-live-fp) vs what the replay/backtest said. Read-only.
Size-free measures: %/buy (net_sol / size), win %, rug % (ret < -0.4), buys/day; plus real SOL and intraday max DD.
Same-coin price check: live ret vs the paper bot's recorded outcome ret for the same mint (= the replay's slot-2 result)."""
import json, collections, datetime as dt
B = '/root/aiden-bot/'
day = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime('%m-%d')
OUT = {}
for l in open(B + 'data/outcomes.jsonl'):
    o = json.loads(l); OUT[o['mint']] = o
def trades(d):
    T = {}
    for l in open(B + d + '/trades.jsonl'):
        t = json.loads(l)
        if t.get('dry') or t.get('probe'): continue
        T[t['id']] = t
    return [t for t in T.values() if t.get('state') == 'closed' and t.get('net_sol') is not None]
def dec(d, key):
    D = {}
    for l in open(B + d + '/decisions.jsonl'):
        if key and key not in l: continue
        r = json.loads(l)
        if r.get('live'): D[r['mint']] = r
    return D
def stats(xs, lab):
    xs = sorted(xs, key=lambda t: t['opened_at'])
    n = len(xs)
    if not n: print(f'{lab:26s} n=0'); return
    net = sum(t['net_sol'] for t in xs); sz = sum(t['size_sol'] for t in xs)
    c = pk = dd = 0
    for t in xs: c += t['net_sol']; pk = max(pk, c); dd = min(dd, c - pk)
    w = sum(t['net_sol'] > 0 for t in xs); rug = sum((t.get('ret') or 0) < -0.4 for t in xs)
    hrs = (xs[-1]['opened_at'] - xs[0]['opened_at']) / 3600 or 1
    print(f'{lab:26s} n={n:4d}  SOL {net:+.3f}  %/buy {net/sz*100:+5.1f}  win {w/n*100:3.0f}%  rug {rug/n*100:3.0f}%  maxDD {dd:+.3f}  buys/day~{n/hrs*24:4.0f}  avg size {sz/n:.4f}')
def same_coin(xs, lab, paper_size=None):
    p = [(t, OUT[t['mint']]) for t in xs if t['mint'] in OUT]
    if not p: return
    gl = sum((t.get('proceeds_sol', 0) or 0) / t['size_sol'] - 1 for t, o in p) / len(p) if all('proceeds_sol' in t for t, _ in p) else None
    lr = sum(t['ret'] for t, o in p) / len(p); pr = sum(o['ret'] for t, o in p) / len(p)
    same = sum(t.get('why') == o.get('why') for t, o in p)
    print(f'  same coins vs replay outcome ({len(p)}/{len(xs)}): live ret avg {lr*100:+.1f}%  replay ret avg {pr*100:+.1f}%  same exit {same/len(p)*100:.0f}%')

print('=== V1F live (aiden-live), by UTC day of the buy')
L = trades('data-live'); D = dec('data-live', '"f1fix"')
L = [t for t in L if (t.get('stack') or {}).get('leg') != 2]
for d in sorted({day(t['opened_at']) for t in L if t['opened_at'] >= 1796169600}):
    xs = [t for t in L if day(t['opened_at']) == d]
    lines = sorted({round((D.get(t['mint']) or {}).get('f1fix', {}).get('cut') or 0, 4) for t in xs})
    stats(xs, f'{d} line {lines[:3]}'); same_coin(xs, d)
# did live buy what the rule picked? (V1F pick = score >= line) since V1F decided
picks = [r for r in D.values() if (r.get('f1fix') or {}).get('pick') and r['t0'] >= 1796226139]
acts = collections.Counter((r.get('action') if r.get('action') != 'skipped' else 'skipped: ' + str(r.get('why'))[:40]) for r in picks)
print('V1F picks since V1F on:', len(picks), dict(acts.most_common(8)))

print('\n=== FP live (aiden-live-fp) vs paper fp (same model and rule = its replay)')
F = trades('data-live-fp')
stats(F, 'FP live')
same_coin(F, 'fp')
P = {}
for l in open(B + 'data/trades.jsonl'):
    t = json.loads(l)
    if t.get('model') == 'fp' and t.get('net_sol') is not None and not t.get('gap'): P[t['mint']] = t
t0 = min(t['opened_at'] for t in F) if F else 0
pp = [t for t in P.values() if t['ts'] >= t0 - 2]
lm = {t['mint'] for t in F}; pm = {t['mint'] for t in pp}
print(f'paper fp since FP live start: {len(pp)} buys, net at 0.05 {sum(t["net_sol"] for t in pp)*0.5:+.3f}, %/buy {sum(t["net_sol"] for t in pp)/len(pp)/0.1*100:+.1f}, rug {sum(t["ret"]<-0.4 for t in pp)/len(pp)*100:.0f}%')
print(f'coins: both {len(lm & pm)}, live only {len(lm - pm)}, paper only {len(pm - lm)}')
both = [t for t in F if t['mint'] in pm]
print(f'on shared coins: live {sum(t["net_sol"] for t in both):+.3f}  paper@0.05 {sum(P[t["mint"]]["net_sol"]*0.5 for t in both):+.3f}  live ret avg {sum(t["ret"] for t in both)/max(1,len(both))*100:+.1f}%  paper ret avg {sum(P[t["mint"]]["ret"] for t in both)/max(1,len(both))*100:+.1f}%')
FD = dec('data-live-fp', None)
po = [m for m in pm - lm]
print('paper-only coins, live reason:', collections.Counter(str((FD.get(m) or {}).get('action')) + ' ' + str((FD.get(m) or {}).get('why'))[:40] for m in po).most_common(6))
print('live-only coins:', collections.Counter(str((FD.get(m) or {}).get('why'))[:40] for m in lm - pm).most_common(4))
