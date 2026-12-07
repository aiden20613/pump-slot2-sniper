"""All pump.fun trades of one wallet in pump-feed relay recordings + overlap with our live trades.
usage: wallet_trades.py <wallet> <frames...>"""
import sys, gzip, re, base64, struct, json, collections, time
from multiprocessing import Pool
ALPH = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = ALPH[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
def b58d(s):
    n = 0
    for c in s: n = n * 58 + ALPH.index(c)
    return n.to_bytes(32, 'big')
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)')
W = sys.argv[1]; WB = b58d(W); WB64 = None
def work(f):
    out = []; first = {}
    try:
      fh = gzip.open(f, 'rb')
      for line in fh:
            if b'vdt/007m' not in line or b'"err":null' not in line: continue
            slot = int(RE_SLOT.search(line).group(1))
            for p in RE_PD.findall(line):
                try: raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                except Exception: continue
                if len(raw) < 97: continue
                mint = raw[8:40]
                if mint not in first: first[mint] = slot
                if raw[57:89] != WB: continue
                sol, tok = struct.unpack_from('<QQ', raw, 40); isb = raw[56]; ts = struct.unpack_from('<q', raw, 89)[0]
                vsr, vtr = struct.unpack_from('<QQ', raw, 97) if len(raw) >= 113 else (0, 0)
                out.append((b58(mint), slot, ts, isb, sol / 1e9, tok, vsr / 1e9))
    except EOFError:
        pass   # the current hour's file is still being written
    return out, {b58(k): v for k, v in first.items()}
if __name__ == '__main__':
    with Pool(6) as p: R = p.map(work, sys.argv[2:])
    ev = [e for r in R for e in r[0]]; first = {}
    for r in R:
        for k, v in r[1].items(): first[k] = min(v, first.get(k, v))
    by = collections.defaultdict(list)
    for e in ev: by[e[0]].append(e)
    ours = {}
    for bot, f in (('V1F', '/root/aiden-bot/data-live/trades.jsonl'), ('fp', '/root/aiden-bot/data-live-fp/trades.jsonl')):
        for l in open(f):
            t = json.loads(l)
            if not t.get('dry') and not t.get('probe'): ours.setdefault(t['mint'], {})[bot] = t
    rows = []
    for m, L in by.items():
        L.sort(key=lambda e: (e[1], e[2]))
        b = [e for e in L if e[3]]; s = [e for e in L if not e[3]]
        bs = sum(e[4] for e in b); ss = sum(e[4] for e in s)
        rel = b[0][1] - first.get(m, b[0][1]) if b else None
        hold = (s[-1][2] - b[0][2]) if b and s else None
        o = ours.get(m, {})
        rows.append(dict(mint=m, t=b[0][2] if b else L[0][2], buy_sol=bs, sell_sol=ss, pnl=ss - bs, slot_rel=rel, hold=hold, nb=len(b), ns=len(s),
                         curve=b[0][6] if b else None, ours='+'.join(sorted(o)), our_ret=round(list(o.values())[0]['ret'], 3) if o else None,
                         name=(list(o.values())[0].get('name') if o else None)))
    json.dump(rows, open('/root/.hermes/cache/scratch/wallet_trades.json', 'w'))
    rows.sort(key=lambda r: r['t'])
    print(f'wallet {W}: {len(rows)} coins, {sum(r["nb"] for r in rows)} buys, {sum(r["ns"] for r in rows)} sells in {len(sys.argv)-2} hour files')
    if rows:
        print(f"buy SOL total {sum(r['buy_sol'] for r in rows):.2f}, sell SOL {sum(r['sell_sol'] for r in rows):.2f}, own PnL {sum(r['pnl'] for r in rows):+.3f} (unsold coins count as 0)")
        sr = collections.Counter(r['slot_rel'] for r in rows); print('first buy slot after create:', sorted(sr.items())[:10])
        ov = [r for r in rows if r['ours']]; print(f'coins we also traded: {len(ov)} ->', collections.Counter(r['ours'] for r in ov))
        for r in rows[-40:]:
            print(f"{time.strftime('%m-%d %H:%M:%S', time.gmtime(r['t']))} {r['mint'][:8]} slot+{r['slot_rel']} buy {r['buy_sol']:.3f} sell {r['sell_sol']:.3f} pnl {r['pnl']:+.3f} hold {r['hold'] if r['hold'] is None else round(r['hold'])}s curve {r['curve'] and round(r['curve'],1)} ours {r['ours'] or '-'} {r['name'] or ''} {r['our_ret'] if r['our_ret'] is not None else ''}")
