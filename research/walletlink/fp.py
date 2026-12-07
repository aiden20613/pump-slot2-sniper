"""Fingerprints of whale buy txs vs the pumped coins' create txs (from cached histories): signers, fee payer, CU limit/price,
tips (Jito 8 accounts + other small transfers to common receivers), ALTs, durable nonce. Also timing: first strong link
time between whale and creator side vs the whale buy. Out: research/walletlink/fingerprints.txt"""
import json, sqlite3, zlib, collections, struct
S = '/root/.hermes/cache/scratch/walletlink'; OUT = '/root/aiden-bot/research/walletlink'
JITO = {'96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5', 'HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe', 'Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY',
        'ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49', 'DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh', 'ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt',
        'DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL', '3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT'}
PUMP = '6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P'
AL = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58d(s):
    n = 0
    for c in s: n = n * 58 + AL.index(c)
    b = n.to_bytes((n.bit_length() + 7) // 8, 'big') if n else b''
    return b'\0' * (len(s) - len(s.lstrip('1'))) + b
def cbdec(lst):
    lim = price = None
    for d in lst:
        b = b58d(d)
        if b and b[0] == 2 and len(b) >= 5: lim = struct.unpack_from('<I', b, 1)[0]
        if b and b[0] == 3 and len(b) >= 9: price = struct.unpack_from('<Q', b, 1)[0]
    return lim, price
C = json.load(open(f'{S}/cases.json'))
db = sqlite3.connect(f'{S}/cache/hist.sqlite')
def hist(a):
    r = db.execute('select txs from h where k like ?', (a + '|%',)).fetchone()
    return json.loads(zlib.decompress(r[0])) if r else []
H = {}
def h(a):
    if a not in H: H[a] = hist(a)
    return H[a]
def desc(t, who):
    lim, price = cbdec(t['cb'])
    tips = [(d[:6], l) for s, d, l in t['sol'] if d in JITO]
    small = [(d, l) for s, d, l in t['sol'] if s in t['signers'] and l <= 5_000_000 and d not in JITO]
    return dict(who=who, sig=t['sig'], n_signers=len(t['signers']), fp_is_self=t['fp'] == who, cu_limit=lim, cu_price=price,
                jito=bool(tips), tip=tips[0][1] if tips else None, alts=len(t['alts']), nonce=t['nonce'], small=small, progs=len(t['progs']))
rows = []
for c in C['coins']:
    for r in c['roles']:
        if r['role'] != 'pumped' or not r.get('w_ets'): continue
        w = r['whale']; m = c['mint']
        wb = [t for t in h(w) if PUMP in t['progs'] and any(mm == m and dv > 0 for mm, dv in t['tb']) and not t['err']]
        cr = [t for t in h(c['creator']) if PUMP in t['progs'] and c['creator'] in t['signers'] and abs((t['bt'] or 0) - c['ts']) <= 2 and not t['err']]
        if not wb or not cr: continue
        rows.append((w, c['creator'], m, desc(sorted(wb, key=lambda t: t['slot'])[0], w), desc(sorted(cr, key=lambda t: t['slot'])[0], c['creator'])))
out = [f'pumped coins with both the whale buy and the create tx found in cached histories: {len(rows)}']
for side, k in (('whale buy', 3), ('create', 4)):
    D = [r[k] for r in rows]
    out.append(f"\n{side} txs (n={len(D)}):")
    out.append('  signers: ' + str(collections.Counter(d['n_signers'] for d in D).most_common(6)))
    out.append('  fee payer is the wallet itself: ' + str(sum(d['fp_is_self'] for d in D)))
    out.append('  CU limit: ' + str(collections.Counter(d['cu_limit'] for d in D).most_common(5)))
    out.append('  CU price (micro-lamports): ' + str(collections.Counter(d['cu_price'] for d in D).most_common(5)))
    out.append('  Jito tip in tx: ' + str(sum(d['jito'] for d in D)) + '  tip lamports: ' + str(collections.Counter(d['tip'] for d in D if d['tip']).most_common(5)))
    out.append('  ALTs used: ' + str(sum(1 for d in D if d['alts'])) + '   durable nonce: ' + str(sum(d['nonce'] for d in D)))
# per whale: whale-buy CU fingerprint vs its creators' create CU fingerprint
out.append('\nper whale: whale-buy (CU limit, price, jito) most common | create (CU limit, price, jito, signers) most common')
byw = collections.defaultdict(list)
for w, cr, m, a, b in rows: byw[w].append((a, b))
for w, L in byw.items():
    wa = collections.Counter((a['cu_limit'], a['cu_price'], a['jito']) for a, b in L).most_common(2)
    cb = collections.Counter((b['cu_limit'], b['cu_price'], b['jito'], b['n_signers']) for a, b in L).most_common(2)
    out.append(f"  {w[:8]} n={len(L):3d} whale {wa} | create {cb}")
open(f'{OUT}/fingerprints.txt', 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
