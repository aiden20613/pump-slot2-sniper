"""Hand check of a non-SOL launch's outcome straight from the raw pump-feed relay lines (independent of the engine):
decode the CreateEvent (full create tx, innerInstructions self-CPI) and every TradeEvent of the mint from logsNotification
lines ("Program data:"), read the quote tail (quote_mint, quote_amount, virtual/real quote reserves), order trades by slot
(within a slot by the token-reserve chain), entry = curve after the last trade of slots <= c_slot + 2, exits +30% / -20% /
120 s (trades with ts - t0 <= 120), 0.1 SOL scale on the SOL-equivalent curve (x * 30e9 / vq0), fee = fee_bps +
creator_fee_bps, 0.0003 SOL per tx. Compares with the engine's row in launches/<day>.parquet.
    python handcheck.py MINT DAY [TP SL H]
(nonsol-exits copy: any TP / SL / horizon; reads relay files up to 11 min after the launch; compares with the engine row
for +30/-20/120 and with sim/<day>.parquet for every rule.)
"""
import base64, datetime as dt, gzip, json, re, struct, subprocess, sys
import pandas as pd
MINT, DAY = sys.argv[1], sys.argv[2]
TP, SL, H = (float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (1.3, 0.8, 120)
R = '/root/aiden-bot/research/nonsol-exits'
A = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58d(s):
    n = 0
    for c in s: n = n * 58 + A.index(c)
    b = n.to_bytes((n.bit_length() + 7) // 8, 'big')
    return b'\0' * (len(s) - len(s.lstrip('1'))) + b
def b58e(b):
    n = int.from_bytes(b, 'big'); s = ''
    while n: n, r = divmod(n, 58); s = A[r] + s
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + s
mb = b58d(MINT); assert len(mb) == 32
needle = base64.b64encode(mb[1:31]).decode()  # TradeEvent: disc(8) + mint(32): bytes 9..38 sit on a base64 boundary
D_TRADE = bytes([189, 219, 127, 211, 78, 230, 97, 238]); D_CREATE = bytes([27, 114, 169, 77, 222, 235, 99, 118])
CPI = bytes([228, 69, 165, 46, 81, 203, 154, 29])
row = pd.read_parquet(f"{__import__('os').environ.get('TAB', R + '/launches')}/{DAY}.parquet").query('mint == @MINT').iloc[0]
t0, c_slot = int(row.ts), int(row.slot)
h0 = dt.datetime.fromtimestamp(t0, dt.timezone.utc)
files = sorted({f'/root/pump-feed/data/frames/{(h0 + dt.timedelta(minutes=m)).strftime("%Y-%m-%d")}/relay-{(h0 + dt.timedelta(minutes=m)).hour:02d}.ndjson.gz' for m in (-1, 0, 4, 8, 11)})

class Rd:
    def __init__(s, b): s.buf = b; s.p = 0
    def take(s, n): v = s.buf[s.p:s.p + n]; assert len(v) == n; s.p += n; return v
    def u64(s): return struct.unpack('<Q', s.take(8))[0]
    def i64(s): return struct.unpack('<q', s.take(8))[0]
    def b(s): return s.take(1)[0] != 0
    def key(s): return s.take(32)
    def st(s): n = struct.unpack('<I', s.take(4))[0]; return s.take(n)

def trade(b):
    r = Rd(b[8:])
    t = dict(mint=r.key(), sol=r.u64(), tokens=r.u64(), is_buy=r.b(), user=r.key(), ts=r.i64(), vsr=r.u64(), vtr=r.u64(),
             rsr=r.u64(), rtr=r.u64())
    r.key(); fee = r.u64(); r.u64(); r.key(); cfee = r.u64()
    r.u64(); r.b(); r.u64(); r.u64(); r.u64(); r.i64(); r.st()
    rest = b[8 + r.p:]
    off = {117: 37, 125: 37, 151: 71, 159: 71}.get(len(rest))
    q = None
    if off is not None:
        q = (b58e(rest[off:off + 32]),) + struct.unpack('<QQQ', rest[off + 32:off + 56])
    t.update(fee=fee + cfee, quote=q)
    return t

def create(b):
    r = Rd(b[8:])
    name, sym, uri = r.st(), r.st(), r.st(); mint = r.key(); r.key(); r.key(); creator = r.key(); ts = r.i64()
    vtr, vsr, rtr, sup = r.u64(), r.u64(), r.u64(), r.u64(); r.key(); may = r.b(); r.b(); qm = r.key(); vq = r.u64()
    return dict(mint=mint, name=name.decode(errors='replace'), vtr=vtr, vsr=vsr, rtr=rtr, supply=sup, mayhem=may, quote=b58e(qm), vq0=vq)

trades, seen, cr = [], set(), None
for f in files:
    p = subprocess.run(f"zcat {f} | grep -F -e '{needle}' -e '{MINT}'", shell=True, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        x = json.loads(line)
        meth = x['raw'].get('method')
        if meth == 'logsNotification':
            v = x['raw']['params']['result']['value']
            if v.get('err') is not None: continue
            for k, l in enumerate(v['logs']):
                if not l.startswith('Program data: '): continue
                b = base64.b64decode(l[14:])
                if b[:8] == D_TRADE and b[8:40] == mb:
                    key = (v['signature'], k)
                    if key in seen: continue
                    seen.add(key); t = trade(b); t.update(slot=x['slot'], recv=x['recv_us'], sig=v['signature']); trades.append(t)
                elif b[:8] == D_CREATE and cr is None:
                    c = create(b)
                    if c['mint'] == mb: cr = c
        elif meth == 'transactionNotification' and cr is None:
            tx = x['raw']['params']['result']['transaction']
            for g in (tx.get('meta') or {}).get('innerInstructions') or []:
                for ins in g['instructions']:
                    d = ins.get('data')
                    if not d: continue
                    try: b = b58d(d)
                    except ValueError: continue
                    if b[:8] == CPI and b[8:16] == D_CREATE:
                        c = create(b[8:])
                        if c['mint'] == mb: cr = c
print('create:', {k: v for k, v in cr.items() if k != 'mint'})
vq0 = cr['vq0']
# dedupe the same trade seen twice (two logs copies of one tx): key (sig, rsr, rtr) like the engine
u = {}
for t in trades: u.setdefault((t['sig'], t['quote'][3] if t['quote'] else 0, t['rtr']), t)
tr = sorted(u.values(), key=lambda t: (t['slot'], t['recv']))
print(f'{len(trades)} trade events decoded, {len(tr)} distinct; quote tails present {sum(t["quote"] is not None for t in tr)}; quote mints {set(t["quote"][0] for t in tr if t["quote"])}')
# within-slot chain order on the token reserves
def pre_vtr(t): return t['vtr'] + t['tokens'] if t['is_buy'] else t['vtr'] - t['tokens']
out, prev, i = [], 1_073_000_000_000_000, 0
while i < len(tr):
    j = i
    while j < len(tr) and tr[j]['slot'] == tr[i]['slot']: j += 1
    g = tr[i:j]; chain = []
    cur = next((t for t in g if pre_vtr(t) == prev), None)
    while cur is not None:
        chain.append(cur); nxt = [t for t in g if t not in chain and pre_vtr(t) == cur['vtr']]; cur = nxt[0] if nxt else None
    chain += [t for t in g if t not in chain]
    out += chain; prev = out[-1]['vtr']; i = j
sc = 30e9 / vq0
for t in out:
    q = t['quote']; t['vq'] = q[2] * sc; t['amt'] = q[1] * sc; t['rel'] = t['slot'] - c_slot
e = max(k for k, t in enumerate(out) if t['rel'] <= 2)
ev, et, efee = out[e]['vq'], out[e]['vtr'], out[e]['fee']
ep = ev / et
ex = None
for t in out[e + 1:]:
    if t['ts'] - t0 > H: continue
    px = (t['vq'] / t['vtr']) / ep
    if ex is None and px >= TP: ex = (t, 'take profit')
    elif ex is None and px <= SL: ex = (t, 'stop loss')
if ex is None:
    last = [t for t in out[e + 1:] if t['ts'] - t0 <= H]
    ex = ((last[-1] if last else out[e]), 'time limit')
else:  # the trigger slot's last trade
    s = [t for t in out if t['slot'] == ex[0]['slot']][-1]; ex = (s, ex[1])
xt = ex[0]
lam = 0.1e9 / (1 + efee / 1e4); tok = et - ev * et / (ev + lam)
o = (xt['vq'] - xt['vq'] * xt['vtr'] / (xt['vtr'] + tok)) * (1 - xt['fee'] / 1e4) / 1e9
ret = (o - 0.1 - 0.0006) / 0.1
print(f'hand: entry after slot {out[e]["rel"]} (trade {e+1}/{len(out)}), entry price {ep:.6e} SOL-eq/token, exit {ex[1]} at +{xt["ts"]-t0}s '
      f'price x{(xt["vq"]/xt["vtr"])/ep:.4f}, fee bps {efee:.0f}/{xt["fee"]:.0f}, ret {ret:+.6f}')
print(f'engine: ret {row.ret:+.6f} why {row.why} secs {row.secs} init_vqr {row.init_vqr} (hand {vq0}) quote {row.quote_mint}')
rule = 'tp%d_sl%d_%d' % (round((TP - 1) * 100), round((1 - SL) * 100), H)
sm = pd.read_parquet(f'{R}/sim/{DAY}.parquet').query('mint == @MINT').iloc[0]
print(f'rule {rule}: hand ret {ret:+.6f} {ex[1]}; sim ret {sm["ret_" + rule]:+.6f} why {sm["why_" + rule]} secs {sm["secs_" + rule]}')
print('MATCH sim' if abs(ret - sm['ret_' + rule]) < 1e-6 and ['take profit', 'stop loss', 'time limit'][int(sm['why_' + rule])] == ex[1] else 'DIFFERENT from sim')
if rule == 'tp30_sl20_120':
    print('MATCH engine' if abs(ret - row.ret) < 1e-6 and row.why == ex[1] else 'DIFFERENT from engine')
