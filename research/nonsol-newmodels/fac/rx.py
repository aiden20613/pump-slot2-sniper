"""Rug study relay extractor (read-only on pump-feed recordings).
mode creates: per file all CreateEvents (+ uri) and compact full create tx facts  -> OUT/cr_<tag>.parquet, OUT/ctx_<tag>.jsonl
mode trades:  per file every TradeEvent of launches in OUT/creates_all.parquet with ets - t0 <= 150 s (wallet, reserves, recv time,
              outer program, n events in tx) -> OUT/tr_<tag>.parquet
usage: rx.py creates|trades OUT files...   (4 procs, resumable)"""
import sys, os, gzip, zlib, re, base64, struct, json
from multiprocessing import Pool
import pandas as pd
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58enc(b):
    n = int.from_bytes(b, 'big'); out = bytearray()
    while n:
        n, r = divmod(n, 58); out.append(ALPH[r])
    pad = len(b) - len(b.lstrip(b'\0'))
    return (ALPH[0:1] * pad + bytes(reversed(out))).decode()
def b58dec_bytes(s):
    n = 0
    for c in s.encode(): n = n * 58 + ALPH.index(c)
    full = n.to_bytes((n.bit_length() + 7) // 8, 'big') if n else b''
    pad = len(s) - len(s.lstrip('1'))
    return b'\0' * pad + full
RE_TE = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_CE = re.compile(rb'Program data: (G3KpTd7r[A-Za-z0-9+/=]+)')
RE_SLOT = re.compile(rb'"slot":(\d+)'); RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
RE_RECV = re.compile(rb'"recv_us":(\d+)')
PUMP = '6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P'
JITO = {'96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5', 'HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe', 'Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY',
        'ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49', 'DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh', 'ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt',
        'DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL', '3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT'}
def rstr(d, o):
    n = struct.unpack_from('<I', d, o)[0]; return d[o + 4:o + 4 + n].decode('utf-8', 'replace'), o + 4 + n
def tag_of(f): return f.split('/')[-2] + '_' + f.split('/')[-1].split('.')[0].replace('relay-', '')
def u64(d, o):
    v = struct.unpack_from('<Q', d, o)[0]; return v if v < 2 ** 62 else -1
def cb_parse(data58):
    try: b = b58dec_bytes(data58)
    except Exception: return None, None
    if not b: return None, None
    if b[0] == 2 and len(b) >= 5: return 'limit', struct.unpack_from('<I', b, 1)[0]
    if b[0] == 3 and len(b) >= 9: return 'price', struct.unpack_from('<Q', b, 1)[0]
    return None, None
def ctx_facts(j):
    r = j['raw']['params']['result']; tx = r['transaction']; msg = tx['transaction']['message']; meta = tx['meta'] or {}
    ak = msg['accountKeys']; keys = [a['pubkey'] for a in ak]
    signers = [a['pubkey'] for a in ak if a.get('signer')]
    alt_n = sum(1 for a in ak if a.get('source') == 'lookupTable')
    top = [i.get('programId') for i in msg['instructions']]
    cu_lim = cu_px = None; tips = []; xfers = []; n_ata = 0
    for i in msg['instructions']:
        if i.get('programId') == 'ComputeBudget111111111111111111111111111111':
            k, v = cb_parse(i.get('data', ''))
            if k == 'limit': cu_lim = v
            elif k == 'price': cu_px = v
        p = i.get('parsed') if isinstance(i.get('parsed'), dict) else None
        if p and i.get('program') == 'system' and p.get('type') == 'transfer':
            inf = p['info']; xfers.append((inf.get('destination'), inf.get('lamports')))
            if inf.get('destination') in JITO: tips.append(inf.get('lamports'))
        if i.get('programId') == 'ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL': n_ata += 1
    logs = meta.get('logMessages') or []
    # outer program that invoked pump create
    tool = None; stack = []; ixn = []
    for l in logs:
        if l.endswith(' invoke [1]'): stack = [l.split()[1]]
        elif ' invoke [' in l: stack.append(l.split()[1])
        if l.startswith('Program log: Instruction: '):
            ixn.append((stack[-1][:6] if stack else '?') + ':' + l[26:])
        if PUMP in l and 'invoke' in l and tool is None and stack: tool = stack[0]
    n_te = sum(1 for l in logs if l.startswith('Program data: vdt/007m'))
    inner_buys = []
    for l in logs:
        if l.startswith('Program data: vdt/007m'):
            try:
                d = base64.b64decode(l[14:] + '=' * (-len(l[14:]) % 4))
                inner_buys.append((b58enc(d[57:89]), u64(d, 40) / 1e9, d[56]))
            except Exception: pass
    mint = None
    for b in meta.get('postTokenBalances') or []:
        if b.get('mint') != 'So11111111111111111111111111111111111111112': mint = b.get('mint'); break
    holders = sorted({b.get('owner') for b in meta.get('postTokenBalances') or [] if b.get('mint') == mint})
    pre = meta.get('preBalances') or []; post = meta.get('postBalances') or []
    return dict(sig=r['signature'], slot=r['slot'], tx_index=r.get('transactionIndex'), recv_us=j.get('recv_us'), late=bool(j.get('detected_wall_ms')),
                mint=mint, payer=keys[0], signers=signers, n_keys=len(keys), alt_n=alt_n, top=top, tool=tool, ixn=ixn[:12],
                cu_limit=cu_lim, cu_price=cu_px, tips=tips, xfers=xfers[:12], n_ata_ix=n_ata, fee=meta.get('fee'), cu=meta.get('computeUnitsConsumed'),
                n_te=n_te, inner_buys=inner_buys[:30], holders_after=len(holders),
                payer_pre=pre[0] if pre else None, payer_post=post[0] if post else None, version=tx.get('version'),
                bal={keys[k]: (pre[k], post[k]) for k in range(min(len(keys), len(pre))) if ak[k].get('signer')})
def work_creates(a):
    f, od = a; tag = tag_of(f)
    if os.path.exists(f'{od}/cr_{tag}.parquet'): return tag, 'skip'
    crows = []; err = ''; seen = set(); ctx = open(f'{od}/ctx_{tag}.jsonl.tmp', 'w'); nctx = 0
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                head = line[:400]
                if b'transactionNotification' in line[:300]:
                    try:
                        j = json.loads(line); c = ctx_facts(j); ctx.write(json.dumps(c) + '\n'); nctx += 1
                    except Exception as e:
                        pass
                    continue
                if b'G3KpTd7r' not in line: continue
                if b'"err":null' not in line: continue
                ms = RE_SLOT.search(line); mg = RE_SIG.search(line); mr = RE_RECV.search(head)
                if not ms or not mg: continue
                for p in RE_CE.findall(line):
                    try:
                        d = base64.b64decode(p + b'=' * (-len(p) % 4))
                        nm, o = rstr(d, 8); sy, o = rstr(d, o); uri, o = rstr(d, o)
                        mint = d[o:o + 32]; bc = d[o + 32:o + 64]; user = d[o + 64:o + 96]; creator = d[o + 96:o + 128]; ts = struct.unpack_from('<q', d, o + 128)[0]
                        tail = d[o + 136:]
                    except Exception: continue
                    m = b58enc(mint)
                    if m in seen: continue
                    seen.add(m)
                    crows.append((m, int(ms.group(1)), ts, nm, sy, uri, b58enc(user), b58enc(creator), mg.group(1).decode(), int(mr.group(1)) if mr else None, len(tail), tail[-1] if tail else None))
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    ctx.close(); os.replace(f'{od}/ctx_{tag}.jsonl.tmp', f'{od}/ctx_{tag}.jsonl')
    pd.DataFrame(crows, columns=['mint', 'slot', 'ts', 'name', 'symbol', 'uri', 'user', 'creator', 'sig', 'recv_us', 'tail_len', 'tail_last']).to_parquet(f'{od}/cr_{tag}.parquet')
    return tag, len(crows), nctx, err
CRE = None
def init_trades(od):
    global CRE
    C = pd.read_parquet(f'{od}/creates_all.parquet', columns=['mint', 'slot', 'ts'])
    CRE = {}
    for m, s, t in zip(C.mint, C.slot, C.ts):
        b = b58dec_bytes(m)
        CRE[base64.b64encode(b[1:25])] = (b, int(s), int(t))
def outer_of(logs_line):
    return None
RE_INV1 = re.compile(rb'"Program ([1-9A-HJ-NP-Za-km-z]{32,44}) invoke \[1\]"')
def work_trades(a):
    f, od = a; tag = tag_of(f)
    if os.path.exists(f'{od}/tr_{tag}.parquet'): return tag, 'skip'
    trows = []; err = ''; seen = set()
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'vdt/007m' not in line: continue
                if b'logsNotification' not in line[:2000]: continue
                if b'"err":null' not in line: continue
                ms = RE_SLOT.search(line); mg = RE_SIG.search(line); mr = RE_RECV.search(line[:400])
                if not ms or not mg: continue
                slot = int(ms.group(1)); sig = mg.group(1).decode()
                tes = RE_TE.findall(line); hit = False
                for ei, p in enumerate(tes):
                    k = p[12:44]; c = CRE.get(k)
                    if c is None or (sig, ei) in seen: continue
                    try: d = base64.b64decode(p + b'=' * (-len(p) % 4))
                    except Exception: continue
                    if len(d) < 129 or d[8:40] != c[0]: continue
                    ets = struct.unpack_from('<q', d, 89)[0]
                    if ets - c[2] > 150: continue
                    seen.add((sig, ei))
                    if not hit:
                        inv = RE_INV1.findall(line); outer = inv[0].decode() if inv else None; hit = True
                    trows.append((b58enc(d[8:40]), slot, slot - c[1], sig, ei, len(tes), d[56], u64(d, 40) / 1e9, u64(d, 48) / 1e6, b58enc(d[57:89]), ets,
                                  u64(d, 97), u64(d, 105), u64(d, 113), int(mr.group(1)) if mr else None, outer))
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    pd.DataFrame(trows, columns=['mint', 'slot', 'rel', 'sig', 'ei', 'n_te', 'is_buy', 'sol', 'tok', 'user', 'ets', 'vsr', 'vtr', 'rsr', 'recv_us', 'outer']).to_parquet(f'{od}/tr_{tag}.tmp')
    os.replace(f'{od}/tr_{tag}.tmp', f'{od}/tr_{tag}.parquet')
    return tag, len(trows), err
if __name__ == '__main__':
    mode, od, files = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(od, exist_ok=True)
    if mode == 'creates':
        with Pool(4) as pool:
            for r in pool.imap_unordered(work_creates, [(f, od) for f in files]): print(r, flush=True)
    else:
        with Pool(4, initializer=init_trades, initargs=(od,)) as pool:
            for r in pool.imap_unordered(work_trades, [(f, od) for f in files]): print(r, flush=True)
