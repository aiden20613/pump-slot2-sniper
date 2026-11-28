"""Quick check of a recorder day: per-key peak RPC rate, availability by 0.35/2/5 s, 2 sample rows per file (long fields cut).
usage: check.py [DAY] [SINCE_EPOCH]"""
import json, sys, os, time, collections, gzip
D = '/root/aiden-bot/data-rugrec/' + (sys.argv[1] if len(sys.argv) > 1 else time.strftime('%Y-%m-%d', time.gmtime()))
SINCE = float(sys.argv[2]) if len(sys.argv) > 2 else 0
def rd(n):
    p = f'{D}/{n}.jsonl'
    if not os.path.exists(p): p += '.gz'
    if not os.path.exists(p): return []
    return [json.loads(l) for l in (gzip.open(p, 'rt') if p.endswith('.gz') else open(p))]
C = {r['mint']: r for r in rd('creates') if r['recv_us'] / 1e6 >= SINCE}
t0 = {m: r['recv_us'] / 1e6 for m, r in C.items()}
calls = collections.defaultdict(list)
F = [r for r in rd('funding') if r['mint'] in C]; M = [r for r in rd('moves') if r['mint'] in C]; X = [r for r in rd('meta') if r['mint'] in C]
for r in F:
    for c in r['calls']:
        if 'key' in c: calls[c['key']].append(t0[r['mint']] + c['t_req_s'])
for r in M:
    c = r.get('call') or {}
    if 'key' in c: calls[c['key']].append(t0[r['mint']] + c['t_req_s'])
for k, ts in sorted(calls.items()):
    ts.sort(); mx = 0; j = 0
    for i in range(len(ts)):
        while ts[i] - ts[j] >= 1.0: j += 1
        mx = max(mx, i - j + 1)
    span = (ts[-1] - ts[0]) / 60 if len(ts) > 1 else 1
    print(f'{k}: {len(ts)} calls, {len(ts) / max(span, 1e-9):.1f}/min avg, peak {mx} in any 1 s window')
first = {}
for r in X:
    if r['mint'] not in first or r['ok']: first.setdefault(r['mint'], None)
    if r['ok'] and first.get(r['mint']) is None: first[r['mint']] = r
def by(ts, lim): return f'{100 * sum(1 for t in ts if t is not None and t <= lim) / max(len(ts), 1):.0f}%'
jt = [min((f['t_req_s'] + f['lat_ms'] / 1000 for f in r['fetches'] if f['what'] == 'json' and f['ok']), default=None) if r else None for r in first.values()]
it = [min((f['t_req_s'] + f['lat_ms'] / 1000 for f in r['fetches'] if f['what'] == 'image' and f['ok']), default=None) if r else None for r in first.values()]
print(f'launches {len(C)}: metadata JSON in hand by 0.35 s {by(jt, .35)}, 2 s {by(jt, 2)}, 5 s {by(jt, 5)}, ever {by(jt, 99)}; image by 0.35 s {by(it, .35)}, 2 s {by(it, 2)}, 5 s {by(it, 5)}, ever {by(it, 99)}')
f1 = {}
for r in F:
    if r.get('funder') and r['mint'] not in f1: f1[r['mint']] = r['t_done_s']
busy = {r['mint'] for r in F}
ft = [f1.get(m) for m in busy]
print(f'busy {len(busy)}: funder found by 2 s {by(ft, 2)}, 5 s {by(ft, 5)}, 20 s {by(ft, 20)}, ever {by(ft, 99)}')
r1 = [r for r in M if r['kind'] == 'round']
for rn in (1, 2, 3):
    g = [r for r in r1 if r['round'] == rn and r.get('ok')]
    if g: print(f'moves round {rn}: {len(g)} rows, t_req med {sorted(r["call"]["t_req_s"] for r in g)[len(g) // 2]:.2f} s, sigs visible med {sorted(r.get("n_sigs", 0) for r in g)[len(g) // 2]}, truncated {sum(1 for r in g if r.get("truncated"))}')
tx = [r for r in M if r['kind'] == 'tx' and r.get('ok')]
print(f'moves tx rows {len(tx)}: with SPL transfers {sum(1 for r in tx if r.get("xf"))}, ATA creations {sum(len(r.get("atas") or []) for r in tx)}, closes {sum(len(r.get("closes") or []) for r in tx)}, curve_xf {sum(1 for r in tx if r.get("curve_xf"))}')
def cut(v):
    if isinstance(v, str) and len(v) > 60: return v[:44] + '…'
    if isinstance(v, list): return [cut(x) for x in v[:3]] + (['…'] if len(v) > 3 else [])
    if isinstance(v, dict): return {k: cut(x) for k, x in list(v.items())[:14]}
    return v
pick = dict(creates=list(C.values()), slot1=[r for r in rd('slot1') if r['mint'] in C and r['busy']], meta=[r for r in X if r['ok']],
            funding=[r for r in F if r.get('funder')], moves=[r for r in tx if r.get('xf')] + [r for r in M if r['kind'] == 'round' and r['round'] == 2],
            images=[r for r in rd('images') if r['mint'] in C])
for n, rows in pick.items():
    print(f'--- {n} ({len(rows)} rows)')
    for r in rows[:2]: print(json.dumps(cut(r), ensure_ascii=False)[:900])
