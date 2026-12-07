"""Strict edges from the cached compact histories (no refetch). For every fetched wallet A and each of its txs:
  cosign      A and X both SIGNED the same tx                                  (strong: one operator holds both keys)
  paid_by     X is fee payer of a tx A signed                                   (strong)
  sol_in/out  system transfer >= 0.05 SOL between A and X                        (strong; direct funding / sweep)
  close_in    A receives the rent of a token account owned (and closed) by X     (strong: X signed it)
  rent_to     A's token account closed with rent to X                            (strong: A signed it)
  airdrop_fp  X pays the fee of a >5-transfer token spray that A signed          (strong)
  delta_in    A gains >= 0.05 SOL (not by system transfer) in a tx paid by X, A not signing (medium)
  tok_in/out  token transfer in a small (<=5 transfers) tx                       (medium)
  ata_by/ata_for  X paid for A's token account / A paid for X's                  (medium; airdrop prep)
  airdrop_from A received a spray from X                                         (weak: spam airdrops)
Out: scratch/walletlink/edges_strict.jsonl (one row per (A, X, kind) with first + all-count evidence)."""
import json, sqlite3, zlib, collections, sys
S = '/root/.hermes/cache/scratch/walletlink'
MIN = 0.05e9
NOTW = {'11111111111111111111111111111111', '6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P', 'pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA',
        'ComputeBudget111111111111111111111111111111', 'So11111111111111111111111111111111111111112'}
STRENGTH = dict(cosign='strong', paid_by='strong', sol_in='strong', sol_out='strong', close_in='strong', rent_to='strong',
                airdrop_fp='strong', delta_in='medium', tok_in='medium', tok_out='medium', ata_by='medium', ata_for='medium',
                airdrop_from='weak')

def edges(addr, txs):
    out = []
    for t in txs:
        if t['err']: continue
        sg = t['signers']; me_sign = addr in sg; sig = t['sig']; bt = t['bt']
        if me_sign:
            for s in sg:
                if s != addr: out.append((s, 'cosign', sig, bt, None))
            if t['fp'] != addr: out.append((t['fp'], 'paid_by', sig, bt, None))
        for s, d, lam in t['sol']:
            if lam < MIN: continue
            if d == addr and s != addr: out.append((s, 'sol_in', sig, bt, lam / 1e9))
            if s == addr and d != addr: out.append((d, 'sol_out', sig, bt, lam / 1e9))
        for acc, dst, ow in t['close']:
            if dst == addr and ow and ow != addr: out.append((ow, 'close_in', sig, bt, None))
            if ow == addr and dst and dst != addr: out.append((dst, 'rent_to', sig, bt, None))
        expl = sum(l for a, b, l in t['sol'] if b == addr) - sum(l for a, b, l in t['sol'] if a == addr)
        if not me_sign and t['d'] is not None and t['d'] - expl >= MIN:
            out.append((t['fp'], 'delta_in', sig, bt, (t['d'] - expl) / 1e9))
        if t['ntok'] > 5:
            if me_sign and t['fp'] != addr: out.append((t['fp'], 'airdrop_fp', sig, bt, None))
            if not me_sign:
                srcs = {so for so, do, mint, amt, auth in t['tok'] if do == addr}
                for so in srcs:
                    if so and so != addr: out.append((so, 'airdrop_from', sig, bt, None))
        elif t['ntok']:
            for so, do, mint, amt, auth in t['tok']:
                if so == addr and do and do != addr: out.append((do, 'tok_out', sig, bt, None))
                if do == addr and so and so != addr: out.append((so, 'tok_in', sig, bt, None))
        if t['nata'] <= 3:
            for payer, wal, mint in t['ata']:
                if wal == addr and payer and payer != addr: out.append((payer, 'ata_by', sig, bt, None))
                if payer == addr and wal and wal != addr: out.append((wal, 'ata_for', sig, bt, None))
    return [o for o in out if o[0] not in NOTW]

if __name__ == '__main__':
    db = sqlite3.connect(f'{S}/cache/hist.sqlite')
    done = set(); fo = open(f'{S}/edges_strict.jsonl', 'w'); n = 0
    meta = {}
    for k, m, blob in db.execute('select k, meta, txs from h'):
        addr = k.split('|')[0]
        if addr in done: continue  # one history per wallet (whale runs may have 2 windows; first is enough)
        done.add(addr)
        txs = json.loads(zlib.decompress(blob)); mm = json.loads(m)
        meta[addr] = dict(n=mm.get('n'), busy=mm.get('busy'), hub=mm.get('hub'), first=mm.get('first'), last=mm.get('last'))
        agg = {}
        for o, kind, sig, bt, sol in edges(addr, txs):
            key = (o, kind)
            e = agg.get(key)
            if e is None: agg[key] = dict(a=addr, b=o, kind=kind, sig=sig, bt=bt, sol=sol or 0, n=1, sol_sum=sol or 0)
            else:
                e['n'] += 1; e['sol_sum'] += sol or 0
                if bt and bt < e['bt']: e.update(sig=sig, bt=bt, sol=sol or 0)
        for e in agg.values(): fo.write(json.dumps(e) + '\n'); n += 1
    json.dump(meta, open(f'{S}/hist_meta.json', 'w'))
    print('wallets', len(done), 'edges', n)
