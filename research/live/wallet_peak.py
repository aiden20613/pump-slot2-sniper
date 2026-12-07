"""Corrected 'tokens traded' table for one wallet: peak measured from OUR slot-2 entry price (not launch).
usage: wallet_peak.py WALLET DAY frames... ; recordings cover each coin's first ~3+ min only."""
import sys, gzip, re, base64, struct, json, collections, time
from multiprocessing import Pool
ALPH = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = ALPH[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)')
W = sys.argv[1]
def work(f):
    ev = []
    try:
        for line in gzip.open(f, 'rb'):
            if b'vdt/007m' not in line or b'"err":null' not in line: continue
            slot = int(RE_SLOT.search(line).group(1))
            for p in RE_PD.findall(line):
                try: raw = base64.b64decode(p + b'=' * (-len(p) % 4))
                except Exception: continue
                if len(raw) < 113: continue
                sol, tok = struct.unpack_from('<QQ', raw, 40); vsr, vtr = struct.unpack_from('<QQ', raw, 97)
                if vsr == 0: continue
                ev.append((b58(raw[8:40]), slot, struct.unpack_from('<q', raw, 89)[0], raw[56], sol / 1e9, b58(raw[57:89]), vsr / vtr))
    except EOFError:
        pass
    return ev
if __name__ == '__main__':
    with Pool(6) as p: E = [e for r in p.map(work, sys.argv[3:]) for e in r]
    E = sorted(set(E), key=lambda e: (e[1], e[2]))
    by = collections.defaultdict(list)
    for e in E: by[e[0]].append(e)
    mine = {e[0] for e in E if e[5] == W}
    O = {}
    for l in open('/root/aiden-bot/data/outcomes.jsonl'):
        o = json.loads(l); O[o['mint']] = o
    LT = {}
    for l in open('/root/aiden-bot/data-live-whale/trades.jsonl'):
        t = json.loads(l)
        if not t.get('dry') and not t.get('probe'): LT[t['mint']] = t
    rows = []
    for m in mine:
        L = by[m]; c_slot = L[0][1]; t0 = L[0][2]; trig = c_slot + 2
        pre = [e for e in L if e[1] <= trig]; post = [e for e in L if e[1] > trig and e[2] - t0 <= 180]
        if not pre: continue
        p0 = pre[-1][6]; plaunch = L[0][6]
        peak = max([e[6] for e in post], default=p0)
        wb = [e for e in L if e[5] == W and e[3]]; ws = [e for e in L if e[5] == W and not e[3]]
        lt = LT.get(m); o = O.get(m)
        net = None
        if lt and lt.get('state') in ('closed', 'failed'):
            net = lt.get('chain_net_sol') if lt.get('chain_net_sol') is not None else lt.get('net_sol')
        rows.append(dict(t0=t0, m=m, wb=len(wb), wsol=sum(e[4] for e in wb), wdt=(wb[0][2] - t0) if wb else None, ns=len(ws),
                         entry_x=p0 / plaunch, peak_launch=peak / plaunch, peak_ours=peak / p0 - 1,
                         ret=o['ret'] if o else None, why=(o or {}).get('why'), live=lt is not None, net=net))
    rows.sort(key=lambda r: -r['t0'])
    print(f"wallet {W[:8]}: {len(rows)} coins on {sys.argv[2]}; peak within 3 min after our buy")
    print(f"{'launch':8s} {'mint':6s} {'wallet buy':>13s} {'@s':>4s} {'our entry':>9s} {'peak/launch':>11s} {'PEAK vs our buy':>15s} {'bot rule':>9s} {'whale bot real':>14s}")
    for r in rows:
        print(f"{time.strftime('%H:%M:%S', time.gmtime(r['t0']))} {r['m'][:6]} {r['wb']}x {r['wsol']:7.2f} SOL {r['wdt'] if r['wdt'] is not None else '':>4} "
              f"{r['entry_x']:8.2f}x {r['peak_launch']:10.2f}x {100*r['peak_ours']:+14.0f}% "
              f"{(f'{100*r[chr(114)+chr(101)+chr(116)]:+.0f}% ' + (r['why'] or '')[:4]) if r['ret'] is not None else '?':>9s} "
              f"{(f'{r[chr(110)+chr(101)+chr(116)]:+.4f}' if r['net'] is not None else ('bought' if r['live'] else '-')):>14s}")
    big = [r for r in rows if r['wsol'] >= 15]
    if big:
        import statistics as st
        print(f"\ncoins where this wallet bought >=15 SOL: {len(big)}; median peak after our buy {100*st.median(r['peak_ours'] for r in big):+.0f}%, "
              f"median bot rule result {100*st.median(r['ret'] for r in big if r['ret'] is not None):+.0f}%")
