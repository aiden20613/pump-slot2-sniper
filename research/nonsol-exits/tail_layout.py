"""Why 11-25..11-29 have many k-fallback prices: histogram of the TradeEvent tail length (after ix_name) for non-SOL mints
in one relay hour per day (logsNotification lines), vs the engine's known layouts {117, 125, 151, 159}. For trades in the
unknown layout, compare the k-fallback price (vq = vq0*vtr0/vtr) with any u64 in the tail that looks like the virtual
quote reserves. -> val/tail_layout.txt"""
import base64, collections, glob, gzip, json, struct, sys
import pandas as pd
R = '/root/aiden-bot/research/nonsol-exits'
D_TRADE = bytes([189, 219, 127, 211, 78, 230, 97, 238])
out = []
for day, hh in (('2026-11-20', '14'), ('2026-11-24', '14'), ('2026-11-25', '14'), ('2026-11-27', '14'), ('2026-11-29', '14')):
    L = pd.read_parquet(f'{R}/launches/{day}.parquet', columns=['mint', 'quote_mint', 'init_vqr'])
    L = L[L.quote_mint.notna()]
    A = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
    def b58d(s):
        n = 0
        for c in s: n = n * 58 + A.index(c)
        return n.to_bytes(32, 'big')
    M = {b58d(m): v for m, v in zip(L.mint, L.init_vqr)}
    H = collections.Counter(); dev = []
    with gzip.open(f'/root/pump-feed/data/frames/{day}/relay-{hh}.ndjson.gz', 'rb') as f:
        for i, line in enumerate(f):
            if i > 400000: break
            if b'logsNotification' not in line[:300] or b'Program data: vdt/007m' not in line: continue
            x = json.loads(line)
            for l in x['raw']['params']['result']['value']['logs']:
                if not l.startswith('Program data: vdt/007m'): continue
                b = base64.b64decode(l[14:])
                if b[:8] != D_TRADE or b[8:40] not in M: continue
                p = 8 + 32 + 8 + 8 + 1 + 32 + 8   # mint sol tokens is_buy user ts
                vsr, vtr, rsr, rtr = struct.unpack_from('<QQQQ', b, p); p += 32
                p += 32 + 8 + 8 + 32 + 8 + 8   # fee_recipient fee_bps fee creator creator_fee_bps creator_fee
                p += 1 + 8 + 8 + 8 + 8         # track_volume total_unclaimed total_claimed current_sol_volume last_update_ts
                n = struct.unpack_from('<I', b, p)[0]; p += 4 + n
                rest = b[p:]; H[len(rest)] += 1
                if len(rest) not in (117, 125, 151, 159):
                    vq0 = M[b[8:40]]; kq = vq0 * 1_073_000_000_000_000 / vtr
                    cands = [struct.unpack_from('<Q', rest, o)[0] for o in range(0, len(rest) - 7)]
                    best = min(cands, key=lambda c: abs(c - kq) / kq) if cands else None
                    if best: dev.append(abs(best - kq) / kq)
    s = pd.Series(dev)
    out.append(f'{day} relay-{hh} (first 400k lines): non-SOL trade tails by length {dict(sorted(H.items()))}; unknown-layout trades {len(dev)}, '
               f'closest u64 in their tail vs the k-fallback quote reserves: median rel. diff {s.median() if len(s) else float("nan"):.2e}, '
               f'p90 {s.quantile(0.9) if len(s) else float("nan"):.2e}')
    print(out[-1], flush=True)
open(f'{R}/val/tail_layout.txt', 'w').write('\n'.join(out) + '\n')
