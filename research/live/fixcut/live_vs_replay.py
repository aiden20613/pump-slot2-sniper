"""Replay (target-fixcut --f1fix-cut CUT, the live models of that day) vs live data-live/decisions.jsonl (read-only):
V1F scores per mint must be equal; then what the fixed line would have picked vs what live's dynamic line picked.
  python3 live_vs_replay.py REPLAY.jsonl DAY CUT [FROM_UTC_HOUR] [OUT.txt]
Only live decisions at/after FROM_UTC_HOUR (default 1.1 = after the nightly V1F model swap ~01:01 UTC) and before the
replay's last t0."""
import json, sys, datetime as dt

F, DAY, CUT = sys.argv[1], sys.argv[2], float(sys.argv[3])
H0 = float(sys.argv[4]) if len(sys.argv) > 4 else 1.1
d0 = dt.datetime.fromisoformat(DAY).replace(tzinfo=dt.timezone.utc).timestamp()
rep = {}
for l in open(F):
    r = json.loads(l)
    if r.get('f1fix') and r['mint'] not in rep:
        rep[r['mint']] = (r['t0'], r['f1fix'])
tmax = max(t for t, _ in rep.values())
live = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    if '"f1fix"' not in l:
        continue
    r = json.loads(l)
    fx = r.get('f1fix') or {}
    if r['t0'] < d0 + H0 * 3600 or r['t0'] > tmax or fx.get('score') is None or r['mint'] in live:
        continue
    live[r['mint']] = r
both = [m for m in live if m in rep]
diff = [abs(live[m]['f1fix']['score'] - rep[m][1]['s']) for m in both]
out = [f'{DAY} {H0:.1f}h..replay end: live decisions with a V1F score {len(live)} (logged only when score >= cut_q98 / picks), in replay {len(both)}',
       f'V1F score live vs replay: max |diff| {max(diff):.3e}, exact {sum(x == 0 for x in diff)} / {len(both)}']
cuts = sorted({live[m]['f1fix']['cut'] for m in both})
out.append(f'live line(s) (dynamic q98): {cuts}')
win = [r for r in rep.values() if d0 + H0 * 3600 <= r[0] <= tmax]
pf = sum(x['pick'] for _, x in win)
pd_ = sum(x['s'] >= cuts[0] for _, x in win)
out.append(f'replay launches in window {len(win)}: picks at fixed {CUT}: {pf}; at the dynamic {cuts[0]:.4f}: {pd_} '
           f'(live want {sum(1 for m in both if live[m]["want"])}, live raw picks logged {sum(1 for m in both if live[m]["f1fix"].get("pick"))})')
txt = '\n'.join(out)
print(txt)
if len(sys.argv) > 5:
    open(sys.argv[5], 'w').write(txt + '\n')
