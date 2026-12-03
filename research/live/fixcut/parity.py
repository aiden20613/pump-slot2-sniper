"""F1FIX_FIXED_CUT replay parity.  python3 parity.py FIX.jsonl DYN.jsonl OLD.jsonl CUT [OUT.txt]
FIX = target-fixcut f1-replay --f1fix-cut CUT, DYN = the same with --f1fix-cut 0, OLD = the running binary (target-f1fix =
target-live) on the same files and models. Checks: (1) V1F scores identical in all three (fixed changes nothing upstream);
(2) FIX picks == the research rule s >= CUT on the replay's own V1F scores, and its size multiplier == numpy searchsorted
'left' of s - CUT on the tier edges (as scratch/size_by_score.py); (3) DYN picks == s >= the model's q98 (the old rule);
(4) counts fixed vs dynamic. First decision per mint, as cmp_replay.py."""
import bisect, json, sys

FIX, DYN, OLD, CUT = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
EDGES, MULT = [0.0065, 0.0155, 0.0292, 0.0549], [0.5, 1, 1, 1, 2]


def load(f):
    rows = {}
    for l in open(f):
        d = json.loads(l)
        if d.get('f1fix') and d['mint'] not in rows:
            rows[d['mint']] = d['f1fix']
    return rows


fx, dy, od = load(FIX), load(DYN), load(OLD)
out = [f'decisions (first per mint): fixed {len(fx)}, dynamic {len(dy)}, old binary {len(od)}; same mints {set(fx) == set(dy) == set(od)}']
ds = max(abs(fx[m]['s'] - od[m]['s']) for m in fx)
dd = max(abs(dy[m]['s'] - od[m]['s']) for m in dy)
out.append(f'V1F score max |diff|: fixed vs old binary {ds:.3e}, dynamic vs old binary {dd:.3e}')
q98 = {x['cut'] for x in od.values()}
out.append(f"model q98 cutoff (old binary 'cut'): {sorted(q98)}; fixed line(s) {sorted({x['line'] for x in fx.values()})}, "
           f"dynamic line(s) {sorted({x['line'] for x in dy.values()})}")
# (2) fixed: pick and multiplier vs the research rule on the same scores
bad_pick = [m for m, x in fx.items() if x['pick'] != (x['s'] >= CUT)]
bad_mult = [m for m, x in fx.items() if x['pick'] and abs(x['mult'] - MULT[bisect.bisect_left(EDGES, x['s'] - CUT)]) > 1e-12]
npk = sum(x['pick'] for x in fx.values())
out.append(f'FIXED {CUT}: replay picks {npk}, research rule s >= {CUT} picks {sum(x["s"] >= CUT for x in fx.values())}, '
           f'pick mismatches {len(bad_pick)}, tier-multiplier mismatches {len(bad_mult)} (of {npk})')
# (3) dynamic: pick == s >= the model's q98, and fixed=false
cq = list(q98)[0]
bad_dyn = [m for m, x in dy.items() if x['pick'] != (x['s'] >= cq) or x['fixed'] or x['line'] != cq]
out.append(f'DYNAMIC (cut 0): replay picks {sum(x["pick"] for x in dy.values())}, old rule s >= {cq:.6f} picks '
           f'{sum(x["s"] >= cq for x in od.values())}, mismatches {len(bad_dyn)}')
# (4) overlap + tier mix
both = sum(fx[m]['pick'] and dy[m]['pick'] for m in fx)
out.append(f'fixed vs dynamic picks: both {both}, only fixed {npk - both}, only dynamic {sum(x["pick"] for x in dy.values()) - both}')
mf = {k: sum(1 for x in fx.values() if x['pick'] and x['mult'] == k) for k in (0.5, 1, 2)}
md = {k: sum(1 for x in dy.values() if x['pick'] and x['mult'] == k) for k in (0.5, 1, 2)}
out.append(f'tier mix (x0.5 / x1 / x2): fixed {mf[0.5]} / {mf[1]} / {mf[2]}, dynamic {md[0.5]} / {md[1]} / {md[2]}')
ok = ds == 0 and dd == 0 and not bad_pick and not bad_mult and not bad_dyn
out.append('PARITY OK' if ok else 'PARITY FAILED')
txt = '\n'.join(out)
print(txt)
if len(sys.argv) > 5:
    open(sys.argv[5], 'w').write(txt + '\n')
