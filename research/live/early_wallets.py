"""Early buyers (slots 0-1, not the creator) of a coin and each one's early-buy count over the previous 6 h / 1 h,
from pump-feed relay frames (TradeEvent decode). usage: early_wallets.py <replay.jsonl> <mint> <frames...>"""
import sys, gzip, re, base64, struct, json, collections
from multiprocessing import Pool
ALPH = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = ALPH[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)')
def work(f):
    out = []
    with gzip.open(f, 'rb') as fh:
        for line in fh:
            if b'vdt/007m' not in line or b'"err":null' not in line: continue
            slot = int(RE_SLOT.search(line).group(1))
            for p in RE_PD.findall(line):
                try: raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                except Exception: continue
                if len(raw) < 8 + 32 + 8 + 8 + 1 + 32 + 8: continue
                mint = raw[8:40]; sol, tok = struct.unpack_from('<QQ', raw, 40); isb = raw[56]; user = raw[57:89]
                ts = struct.unpack_from('<q', raw, 89)[0]
                if isb: out.append((b58(mint), b58(user), slot, ts, sol))
    return out
if __name__ == '__main__':
    rep, target, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    L = {}
    for l in open(rep):
        d = json.loads(l); L[d['mint']] = (d['c_slot'], d['t0'])
    with Pool(4) as p: ev = [e for r in p.map(work, files) for e in r]
    early = collections.defaultdict(set)   # user -> set of (t0, mint) where it bought in slots 0-1
    buyers_target = []
    for mint, user, slot, ts, sol in ev:
        if mint not in L: continue
        cs, t0 = L[mint]
        if slot - cs <= 1:
            early[user].add((t0, mint))
            if mint == target: buyers_target.append((user, slot - cs, sol / 1e9))
    t = L[target][1]
    seen = {}
    for u, rel, sol in buyers_target:
        seen.setdefault(u, [rel, 0.0]); seen[u][1] += sol
    print(f'target {target} t0 {t}; early buyer wallets found: {len(seen)}')
    rows = []
    for u, (rel, sol) in seen.items():
        c6 = sum(1 for (tt, m) in early[u] if t - 21600 < tt <= t and m != target)
        c1 = sum(1 for (tt, m) in early[u] if t - 3600 < tt <= t and m != target)
        rows.append((c6, c1, u, rel, sol))
    for c6, c1, u, rel, sol in sorted(rows, reverse=True):
        print(f'{u}  slot+{rel}  bought {sol:.4f} SOL   early in {c6:3d} launches (6 h)  {c1:3d} (1 h)')
    json.dump({'target': target, 'rows': rows}, open('/root/.hermes/cache/scratch/qinu/early_wallets.json', 'w'))
