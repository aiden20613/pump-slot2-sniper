"""Check a fixcut_smoke.sh run: every logged decision's buy line / pick / dry-buy size vs the fixed-line rule.
  python3 smoke_check.py DATA_DIR CUT [OUT.txt]"""
import bisect, json, sys

D, CUT = sys.argv[1], float(sys.argv[2])
EDGES, MULT = [0.0065, 0.0155, 0.0292, 0.0549], [0.5, 1, 1, 1, 2]
st = json.load(open(f'{D}/state.json'))
size = st['settings']['size_sol']
dec = [json.loads(l) for l in open(f'{D}/decisions.jsonl')]
tr = {}
for l in open(f'{D}/trades.jsonl'):
    t = json.loads(l)
    tr[t['id']] = t
out = [f"fingerprint {st['fingerprint']}, mode {st['mode']}, line: {st['f1fix_model']['line_text']}, engine decisions {st['stats']['decisions']}, "
       f"logged {len(dec)}, wanted {st['stats']['wanted']}, errors {st['errors']}"]
bad = [r for r in dec if r['f1fix']['cut'] != CUT or not r['f1fix']['fixed'] or r['cut'] != CUT
       or r['f1fix']['pick'] != (r['score'] >= CUT) or r['want'] != (r['score'] >= CUT and not r['paused'])]
out.append(f'decisions with line != {CUT} / fixed false / pick or want != (score >= {CUT}): {len(bad)}')
buys = [r for r in dec if r['action'] in ('dry buy', 'buy sent')]
pos = {t['mint']: t for t in tr.values() if not t.get('probe')}
nb = 0
for r in buys:
    t = pos.get(r['mint'])
    if not t:
        continue
    want = size * MULT[bisect.bisect_left(EDGES, r['score'] - CUT)]
    nb += abs(t['size_sol'] - want) > 1e-12
    out.append(f"  dry buy {r['mint'][:8]} score {r['score']:.4f} margin {r['score'] - CUT:+.4f} (dynamic margin {r['score'] - r['f1fix']['cut_q98']:+.4f}) "
               f"size {t['size_sol']:.5f} expected {want:.5f} state {t.get('state')}")
out.append(f'dry buys {len(buys)}, with a trade record {sum(1 for r in buys if r["mint"] in pos)}, size mismatches {nb}; '
           f'skips {sum(r["action"] == "skipped" for r in dec)}: ' + ', '.join(sorted({(r["why"] or "").split(":")[0] for r in dec if r["action"] == "skipped"})))
txt = '\n'.join(out)
print(txt)
if len(sys.argv) > 3:
    open(sys.argv[3], 'w').write(txt + '\n')
