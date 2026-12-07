"""Independent check of whale-bot live buys against pump-feed recordings (not using the bot's code):
for every LIVE 'want' decision: (1) the trigger coin got a buy >= 15 SOL by a non-creator <= 180 s after its create,
before our coin's create; (2) trigger coin created <= 60 min before ours; (3) both coins' creator first buy rounds (4 dp) to the same dev4.
usage: whale_verify.py frames..."""
import sys, gzip, re, base64, struct, json, collections
from multiprocessing import Pool
ALPH = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = ALPH[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)')
D = [json.loads(l) for l in open('/root/aiden-bot/data-live-whale/decisions.jsonl')]
D = [d for d in D if d.get('live') and d.get('want')]
MINTS = {d['mint'] for d in D} | {d['whale']['by'] for d in D}
def work(f):
    out = []
    try:
        for line in gzip.open(f, 'rb'):
            if b'vdt/007m' not in line or b'"err":null' not in line: continue
            slot = int(RE_SLOT.search(line).group(1))
            for p in RE_PD.findall(line):
                try: raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                except Exception: continue
                if len(raw) < 209: continue
                m = b58(raw[8:40])
                if m not in MINTS: continue
                sol, = struct.unpack_from('<Q', raw, 40)
                out.append((m, slot, struct.unpack_from('<q', raw, 89)[0], raw[56], sol / 1e9, b58(raw[57:89]), b58(raw[177:209])))
    except EOFError:
        pass
    return out
if __name__ == '__main__':
    with Pool(4) as p: ev = [e for r in p.map(work, sys.argv[1:]) for e in r]
    by = collections.defaultdict(list)
    for e in ev: by[e[0]].append(e)
    for m in by: by[m] = sorted(set(by[m]), key=lambda e: (e[1], e[2]))   # relay has each tx twice
    def dev(m):
        L = by.get(m) or []
        if not L: return None
        cr = L[0][6]; b = [e for e in L if e[3] and e[5] == cr and e[1] == L[0][1]]
        return round(sum(e[4] for e in b), 4) if b else 0.0
    ok = collections.Counter(); bad = []
    for d in D:
        w = d['whale']; tr = by.get(w['by']) or []
        t0_tr = tr[0][2] if tr else None
        cr = tr[0][6] if tr else None
        wb = [e for e in tr if e[3] and e[4] >= 15 and e[5] != cr and t0_tr is not None and e[2] - t0_tr <= 180]
        c1 = bool(wb) and wb[0][2] <= d['t0']
        c2 = t0_tr is not None and 0 <= d['t0'] - t0_tr <= 3600
        dv1, dv2 = dev(d['mint']), dev(w['by'])
        c3 = dv1 is not None and dv1 == dv2 == w['dev4'] and dv1 > 0
        ok['whale buy before our launch'] += c1; ok['trigger <= 60 min earlier'] += c2; ok['same creator buy (dev4)'] += c3
        if not (c1 and c2 and c3): bad.append((d['mint'][:8], w['by'][:8], c1, c2, c3, dv1, dv2, w['dev4'], len(tr)))
    print(f'live buy decisions {len(D)}; checks passed:', dict(ok))
    for b in bad[:15]: print('  FAIL', b)
