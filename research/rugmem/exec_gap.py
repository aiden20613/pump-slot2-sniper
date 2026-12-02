# Where do live returns lose vs the backtest/paper on the SAME coins? (real live trades vs paper fp record)
# gross = price move incl. pump fees (live: proceeds/cost - 1; paper: ret + 0.006, its fixed tx cost removed)
# entry: live fill price vs paper's slot-2 price; exit: live sale price vs paper exit price (both lamports / raw token)
import json, collections, statistics as st, time
live = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if t.get('dry') or t.get('probe'): continue
    live[t.get('id') or t['mint']] = t
L = {t['mint']: t for t in live.values() if t.get('state') == 'closed' and (t.get('fill') or {}).get('cost_sol') and (t.get('sale') or {}).get('proceeds_sol') is not None}
pap = {}
for f in ('/root/aiden-bot/data/trades.jsonl', '/root/aiden-bot/data/paused.jsonl'):
    for l in open(f):
        p = json.loads(l)
        if p.get('model') == 'fp' and p.get('entry') and p.get('exit'):
            pap.setdefault(p['mint'], p)
rows = []
for m, t in L.items():
    p = pap.get(m)
    if not p: continue
    f, s = t['fill'], t['sale']
    cost, proc, net = f['cost_sol'], s['proceeds_sol'], t['net_sol']
    pe = p['entry']['vsr'] / p['entry']['vtr']; px = p['exit']['vsr'] / p['exit']['vtr']
    rows.append(dict(m=m, size=cost, why_l=s.get('reason'), why_p=p.get('why'),
                     g_live=proc / cost - 1, g_pap=p['ret'] + 0.006, ret_l=t['ret'], ret_p=p['ret'],
                     fixed_l=(proc - cost - net), entry_r=f['price'] / pe, exit_r=(s.get('price') or 0) / px if px else None,
                     hold_l=(s.get('ms', 0) or 0) / 1000 - t['t0'], hold_p=p.get('secs'), t0=t['t0'], name=t.get('name')))
n = len(rows)
mean = lambda k, R=rows: sum(r[k] for r in R if r[k] is not None) / max(1, sum(1 for r in R if r[k] is not None))
med = lambda k, R=rows: st.median([r[k] for r in R if r[k] is not None])
print(f'shared coins: {n}  (live closed real {len(L)}, paper fp records {len(pap)})')
print(f"return per buy      live {mean('ret_l')*100:+.2f}%   paper {mean('ret_p')*100:+.2f}%   gap {(mean('ret_l')-mean('ret_p'))*100:+.2f} pts")
print(f"gross (price+fees)  live {mean('g_live')*100:+.2f}%   paper {mean('g_pap')*100:+.2f}%   gap {(mean('g_live')-mean('g_pap'))*100:+.2f} pts")
fx = [r['fixed_l'] for r in rows]
print(f"fixed costs per buy live: mean {sum(fx)/n:.6f} SOL median {st.median(fx):.6f} (backtest assumes 0.0006 per buy at any size)")
print(f"  as % of live size: {sum(r['fixed_l']/r['size'] for r in rows)/n*100:.2f}%   backtest at 0.1: 0.60%, at 0.05: 1.20%")
print(f"entry price live/paper: mean {mean('entry_r'):.4f} median {med('entry_r'):.4f}  (>1 = live paid more)")
print(f"exit  price live/paper: mean {mean('exit_r'):.4f} median {med('exit_r'):.4f}  (<1 = live sold lower)")
same = [r for r in rows if r['why_l'] == r['why_p']]
print(f"same exit reason {len(same)}/{n}; gross gap on those {(mean('g_live', same)-mean('g_pap', same))*100:+.2f} pts; on the others {(mean('g_live',[r for r in rows if r not in same])-mean('g_pap',[r for r in rows if r not in same]))*100:+.2f} pts (n={n-len(same)})")
pairs = collections.Counter((r['why_p'], r['why_l']) for r in rows if r['why_l'] != r['why_p'])
print('exit mismatches (paper -> live):', pairs.most_common(8))
by = collections.defaultdict(list)
for r in rows: by[r['why_p']].append(r)
for k, R in by.items():
    print(f"  paper {k:12s} n={len(R):3d} gross gap {(mean('g_live',R)-mean('g_pap',R))*100:+.2f} pts | entry r {mean('entry_r',R):.4f} exit r {mean('exit_r',R):.4f}")
# effect of the entry price alone: paper return re-priced at the live entry
ent = sum(((1 + r['g_pap']) / r['entry_r'] - 1) - r['g_pap'] for r in rows) / n
print(f"entry price effect alone ~ {ent*100:+.2f} pts per buy")
# over time (tips were cut 23 Nov 10:11 UTC)
cut = time.mktime((2026, 11, 23, 10, 11, 0, 0, 0, 0)) - time.timezone
for lab, R in (('before tip change', [r for r in rows if r['t0'] < cut]), ('after tip change', [r for r in rows if r['t0'] >= cut])):
    if R: print(f"{lab}: n={len(R)} fixed {sum(r['fixed_l'] for r in R)/len(R):.6f} SOL/buy, gross gap {(mean('g_live',R)-mean('g_pap',R))*100:+.2f} pts, ret gap {(mean('ret_l',R)-mean('ret_p',R))*100:+.2f} pts")
worst = sorted(rows, key=lambda r: (r['g_live'] - r['g_pap']))[:6]
for r in worst:
    print(f"  worst: {r['name']!s:22.22s} paper {r['why_p']:11s} {r['ret_p']*100:+6.1f}% | live {r['why_l']!s:30.30s} {r['ret_l']*100:+6.1f}% hold {r['hold_l']:.0f}s vs {r['hold_p']}s entry r {r['entry_r']:.3f} exit r {r['exit_r']:.3f}")
json.dump(rows, open('/root/aiden-bot/research/rugmem/exec_gap_rows.json', 'w'))
