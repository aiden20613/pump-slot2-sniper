"""Find wallets whose address starts with PREFIX among NON-SOL pump.fun trades (TradeEvent with sol==0 and vsr==0; the quote
amount/mint sit in the event tail - layout from research/engine-nonsol/src/events.rs quote_tail) in pump-feed relay frames.
usage: nonsol_wallet.py PREFIX frames..."""
import sys, gzip, re, base64, struct, json, collections, time
from multiprocessing import Pool
ALPH = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = ALPH[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)')
PRE = sys.argv[1]
def tail(raw):
    """quote_mint, quote_amount after creator_fee_basis_points (see events.rs)."""
    try:
        o = 8 + 32 + 8 + 8 + 1 + 32 + 8 + 8 + 8 + 8 + 8 + 32 + 8 + 8 + 32 + 8   # .. fee_recipient fee_bps fee creator cfee_bps cfee
        o += 8 + 1 + 8 + 8 + 8 + 8                                               # creator_fee, track_volume, unclaimed, claimed, cur vol, last ts
        n = struct.unpack_from('<I', raw, o)[0]; o += 4 + n                      # ix_name
        rest = raw[o:]; off = {117: 37, 125: 37, 151: 71, 159: 71}.get(len(rest))
        if off is None: return None, None
        b = rest[off:off + 56]; return b58(b[:32]), struct.unpack_from('<Q', b, 32)[0]
    except Exception:
        return None, None
def work(f):
    out = []
    try:
        fh = gzip.open(f, 'rb')
        for line in fh:
            if b'vdt/007m' not in line or b'"err":null' not in line: continue
            for p in RE_PD.findall(line):
                try: raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                except Exception: continue
                if len(raw) < 113: continue
                sol, tok = struct.unpack_from('<QQ', raw, 40)
                vsr = struct.unpack_from('<Q', raw, 97)[0]
                if sol != 0 or vsr != 0: continue           # SOL trade -> skip
                u = b58(raw[57:89])
                if not u.startswith(PRE): continue
                q, amt = tail(raw)
                slot = int(RE_SLOT.search(line).group(1))
                out.append((u, b58(raw[8:40]), slot, struct.unpack_from('<q', raw, 89)[0], raw[56], tok, q, amt))
    except EOFError:
        pass
    return out
if __name__ == '__main__':
    with Pool(6) as p: R = [e for r in p.map(work, sys.argv[2:]) for e in r]
    json.dump(R, open('/root/.hermes/cache/scratch/nonsol_wallet.json', 'w'))
    by = collections.defaultdict(list)
    for e in R: by[e[0]].append(e)
    print(f'prefix {PRE}: {len(by)} wallet(s), {len(R)} non-SOL trades in {len(sys.argv)-2} hour files')
    for w, L in by.items():
        L.sort(key=lambda e: e[3]); mints = collections.Counter(e[1] for e in L); qs = collections.Counter(e[6] for e in L)
        print(f'\nwallet {w}: {len(L)} trades ({sum(e[4] for e in L)} buys / {sum(1-e[4] for e in L)} sells) on {len(mints)} coins, '
              f'{time.strftime("%m-%d %H:%M", time.gmtime(L[0][3]))} .. {time.strftime("%m-%d %H:%M", time.gmtime(L[-1][3]))} UTC; quote mints {dict(qs)}')
        for e in L[-25:]:
            print(f'  {time.strftime("%m-%d %H:%M:%S", time.gmtime(e[3]))} {"BUY " if e[4] else "SELL"} {e[1][:10]} tokens {e[5]/1e6:12.1f}M quote_amount {e[7]}')
    # per-coin result in quote units (buy amount vs sell amount) and slot after the coin's first seen trade
    print('\nper coin (quote = the coin\'s quote token, raw units):')
    pc = collections.defaultdict(lambda: [0, 0, None, None])
    for e in R:
        k = (e[1], e[6]); x = pc[k]
        if e[4]: x[0] += e[7] or 0; x[2] = e[3]
        else: x[1] += e[7] or 0; x[3] = e[3]
    qs = collections.Counter(k[1] for k in pc); print('quote mints:', dict(qs))
    win = sum(1 for v in pc.values() if v[1] > v[0]); print(f'coins {len(pc)}: sold for more than bought on {win}; median hold s',
        sorted((v[3] - v[2]) for v in pc.values() if v[2] and v[3])[len(pc) // 2] if pc else None)
    for (m, q), v in list(pc.items())[:40]:
        print(f'  {m[:10]} quote {str(q)[:8]} in {v[0]} out {v[1]} ratio {v[1]/v[0] if v[0] else float("nan"):.3f}')
