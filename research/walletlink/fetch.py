"""Step 2a: BFS fetch of wallet histories (Helius getTransactionsForAddress, full txs, cached).
Seeds = whales (full history from 16 Nov) + case creators (create +-2 days, incl. own token accounts). Neighbours =
SOL counterparties (>= 0.05 SOL), fee payers / co-signers that are not the wallet, token counterparties of small token
txs, rent destinations of closes, ATA payers, and airdrop-tx signers. Only System-owned (or closed) accounts are
expanded. A wallet with >= CAP txs in the window is a 'busy hub' (recorded, not expanded).
Out: cache/hist.sqlite (addr -> compact txs) + scratch/walletlink/nodes.jsonl. run: skadoosh python fetch.py [maxdepth]"""
import json, os, sys, time, zlib, sqlite3, threading, collections
from concurrent.futures import ThreadPoolExecutor
import rpc

S = '/root/.hermes/cache/scratch/walletlink'
T_START = 1795305600  # 2026-11-23 00:00 UTC
T_SEED = 1794787200   # 2026-11-17 00:00 UTC (whale history start)
CAP = int(os.environ.get('CAP', '8000'))
HUB_SPAN = 6 * 3600  # 1,000 txs within 6 h on the first page = busy hub
MAXD = int(sys.argv[1]) if len(sys.argv) > 1 else 3
NODE_CAP = int(os.environ.get('NODE_CAP', '15000'))
MIN_SOL = 0.05
SYS = '11111111111111111111111111111111'
PUMP = '6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P'
PAMM = 'pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA'
NOT_WALLET = {SYS, PUMP, PAMM, 'ComputeBudget111111111111111111111111111111', 'TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA',
              'TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb', 'ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL',
              'So11111111111111111111111111111111111111112', 'SysvarRent111111111111111111111111111111111'}

_dl = threading.local()
def db():
    c = getattr(_dl, 'c', None)
    if c is None:
        c = sqlite3.connect(f'{rpc.CDIR}/hist.sqlite', timeout=120, check_same_thread=False)
        c.execute('pragma journal_mode=wal')
        c.execute('create table if not exists h (k text primary key, meta text, txs blob)')
        _dl.c = c
    return c


def compact(t, addr):
    tr = t.get('transaction') or {}; m = tr.get('message') or {}; meta = t.get('meta') or {}
    keys = [a['pubkey'] if isinstance(a, dict) else a for a in m.get('accountKeys') or []]
    signers = [a['pubkey'] for a in m.get('accountKeys') or [] if isinstance(a, dict) and a.get('signer')]
    ins = list(m.get('instructions') or [])
    inner = []
    for ii in meta.get('innerInstructions') or []: inner += ii.get('instructions') or []
    progs = sorted({i.get('programId') for i in ins + inner if i.get('programId')})
    cb = [i.get('data') for i in ins if i.get('programId') == 'ComputeBudget111111111111111111111111111111']
    alts = [a.get('accountKey') for a in m.get('addressTableLookups') or []]
    nonce = bool(ins) and isinstance(ins[0].get('parsed'), dict) and ins[0]['parsed'].get('type') == 'advanceNonce'
    own = {}
    for b in (meta.get('preTokenBalances') or []) + (meta.get('postTokenBalances') or []):
        i = b.get('accountIndex')
        if i is not None and i < len(keys): own[keys[i]] = (b.get('owner'), b.get('mint'))
    sol, tok, close, ata = [], [], [], []
    ntok = 0
    for i in ins + inner:
        p = i.get('parsed')
        if not isinstance(p, dict): continue
        inf = p.get('info') or {}; ty = p.get('type'); pg = i.get('program')
        if pg == 'system' and ty in ('transfer', 'transferWithSeed', 'createAccount', 'createAccountWithSeed'):
            src = inf.get('source'); dst = inf.get('destination') or inf.get('newAccount'); lam = inf.get('lamports') or 0
            if src and dst and lam: sol.append([src, dst, lam])
        elif pg in ('spl-token', 'spl-token-2022') and ty in ('transfer', 'transferChecked'):
            ntok += 1
            if len(tok) < 12:
                so = own.get(inf.get('source'), (inf.get('authority') or inf.get('multisigAuthority'), None))[0]
                do, mint = own.get(inf.get('destination'), (None, inf.get('mint')))
                amt = inf.get('tokenAmount', {}).get('uiAmount') if 'tokenAmount' in inf else inf.get('amount')
                tok.append([so or inf.get('authority'), do, mint or inf.get('mint'), amt, inf.get('authority')])
        elif pg in ('spl-token', 'spl-token-2022') and ty == 'closeAccount':
            close.append([inf.get('account'), inf.get('destination'), inf.get('owner')])
        elif pg == 'spl-associated-token-account' and ty in ('create', 'createIdempotent'):
            ata.append([inf.get('source'), inf.get('wallet'), inf.get('mint')])
    d = None
    if addr in keys:
        j = keys.index(addr)
        try: d = meta['postBalances'][j] - meta['preBalances'][j]
        except Exception: d = None
    tb = []
    pre = {(b.get('owner'), b.get('mint')): float((b.get('uiTokenAmount') or {}).get('uiAmount') or 0) for b in meta.get('preTokenBalances') or [] if b.get('owner') == addr}
    post = {(b.get('owner'), b.get('mint')): float((b.get('uiTokenAmount') or {}).get('uiAmount') or 0) for b in meta.get('postTokenBalances') or [] if b.get('owner') == addr}
    for k in set(pre) | set(post):
        dv = post.get(k, 0) - pre.get(k, 0)
        if dv: tb.append([k[1], dv])
    return dict(sig=(tr.get('signatures') or [None])[0], slot=t.get('slot'), bt=t.get('blockTime'), err=meta.get('err') is not None,
                fee=meta.get('fee'), fp=keys[0] if keys else None, signers=signers, progs=progs, cb=cb, alts=alts, nonce=nonce,
                sol=sol, tok=tok, ntok=ntok, close=close[:5], nclose=len(close), ata=ata[:5], nata=len(ata), d=d, tb=tb,
                cu=meta.get('computeUnitsConsumed'), nkeys=len(keys))


def history(addr, gte, lt, cap=CAP, token='none', hubcheck=True):
    k = f'{addr}|{gte}|{lt}|{cap}|{token}'
    r = db().execute('select meta, txs from h where k=?', (k,)).fetchone()
    if r: return json.loads(r[0]), json.loads(zlib.decompress(r[1]))
    out = []; tok = None; full = False; calls = 0
    while True:
        p = {'transactionDetails': 'full', 'sortOrder': 'asc', 'limit': 1000, 'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 1,
             'filters': {'blockTime': {'gte': gte, 'lt': lt}, 'tokenAccounts': token}}
        if tok: p['paginationToken'] = tok
        res = rpc.call('getTransactionsForAddress', [addr, p], cache=False); calls += 1
        if res is None:
            meta = dict(addr=addr, err=True, n=len(out)); break
        data = res.get('data') or []
        out += [compact(t, addr) for t in data]
        tok = res.get('paginationToken')
        if not tok or not data: full = True
        hub = hubcheck and (calls == 1 and len(data) >= 1000 and (data[-1].get('blockTime') or 0) - (data[0].get('blockTime') or 0) < HUB_SPAN)
        if hub:
            meta = dict(addr=addr, n=len(out), busy=True, hub=True, first=out[0]['bt'], last=out[-1]['bt'], calls=calls); break
        if full or len(out) >= cap:
            meta = dict(addr=addr, n=len(out), busy=not full, first=out[0]['bt'] if out else None, last=out[-1]['bt'] if out else None, calls=calls)
            break
    if not meta.get('err'):
        for a in range(5):
            try:
                db().execute('insert or replace into h values (?,?,?)', (k, json.dumps(meta), zlib.compress(json.dumps(out).encode()))); db().commit(); break
            except sqlite3.OperationalError: time.sleep(1 + a)
    return meta, out


def neighbours(addr, txs):
    """-> list of (other, kind, sig, bt, sol)"""
    out = []
    for t in txs:
        if t['err']: continue
        for s, d, lam in t['sol']:
            sol = lam / 1e9
            if sol < MIN_SOL: continue
            if d == addr and s != addr: out.append((s, 'sol_in', t['sig'], t['bt'], sol))
            if s == addr and d != addr: out.append((d, 'sol_out', t['sig'], t['bt'], sol))
        if t['fp'] and t['fp'] != addr and addr in t['signers'] + [x[1] for x in t['sol']] + [x[0] for x in t['sol']]:
            out.append((t['fp'], 'fee_payer', t['sig'], t['bt'], None))
        for s in t['signers']:
            if s != addr and s != t['fp']: out.append((s, 'cosigner', t['sig'], t['bt'], None))
        if t['ntok'] and t['ntok'] <= 5:
            for so, do, mint, amt, auth in t['tok']:
                if so == addr and do and do != addr: out.append((do, 'tok_out', t['sig'], t['bt'], None))
                if do == addr and so and so != addr: out.append((so, 'tok_in', t['sig'], t['bt'], None))
        if t['ntok'] and t['ntok'] > 5 and t['fp'] != addr:
            out.append((t['fp'], 'airdrop_signer', t['sig'], t['bt'], None))
        for acc, dst, ow in t['close']:
            if ow == addr and dst and dst != addr: out.append((dst, 'rent_to', t['sig'], t['bt'], None))
            if dst == addr and ow and ow != addr: out.append((ow, 'close_in', t['sig'], t['bt'], None))
        expl = sum(l for a, b, l in t['sol'] if b == addr) - sum(l for a, b, l in t['sol'] if a == addr)
        if t['d'] is not None and t['d'] - expl >= MIN_SOL * 1e9 and t['fp'] != addr:
            out.append((t['fp'], 'delta_in', t['sig'], t['bt'], (t['d'] - expl) / 1e9))
        for payer, wal, mint in t['ata']:
            if wal == addr and payer and payer != addr: out.append((payer, 'ata_payer', t['sig'], t['bt'], None))
            if payer == addr and wal and wal != addr and len(t['ata']) <= 3: out.append((wal, 'ata_paid_for', t['sig'], t['bt'], None))
    return [o for o in out if o[0] not in NOT_WALLET]


def main():
    C = json.load(open(f'{S}/cases.json'))
    now = int(time.time())
    seeds = {}
    global WH
    WH = set(C['whales'])
    for w in C['whales']: seeds[w] = ('whale', T_SEED, now, 'none')
    cts = collections.defaultdict(list)
    for c in C['coins']: cts[c['creator']].append(c['ts'])
    for cr, tl in cts.items():
        if cr in seeds: continue
        seeds[cr] = ('creator', min(tl) - 2 * 86400, max(tl) + 2 * 86400, 'balanceChanged')
    nodes_f = f'{S}/nodes.jsonl'; done = {}
    if os.path.exists(nodes_f):
        for l in open(nodes_f):
            r = json.loads(l); done[r['addr']] = r
    fo = open(nodes_f, 'a'); lock = threading.Lock()
    owner_cache = {}
    def job(item):
        addr, depth, kind, gte, lt, token, cap = item
        meta, txs = history(addr, gte, lt, cap, token, hubcheck=(kind != 'whale'))
        nb = neighbours(addr, txs)
        rec = dict(addr=addr, depth=depth, kind=kind, n=meta.get('n'), busy=meta.get('busy'), err=meta.get('err'),
                   first=meta.get('first'), last=meta.get('last'), nb=nb)
        with lock:
            fo.write(json.dumps(rec) + '\n'); fo.flush()
        return rec
    level = [(a, 0, v[0], v[1], v[2], v[3], 20000 if v[0] == 'whale' else CAP) for a, v in seeds.items() if a not in done]
    seen = set(seeds) | set(done)
    recs = [r for r in done.values()]
    depth = 0
    while True:
        t0 = time.time()
        if level:
            print(f'depth {depth}: fetching {len(level)}', flush=True)
            with ThreadPoolExecutor(12) as ex:
                for i, r in enumerate(ex.map(job, level)):
                    recs.append(r)
                    if i % 200 == 0: print(f'  {i}/{len(level)} {rpc.STATS} {time.time()-t0:.0f}s', flush=True)
        if depth >= MAXD: break
        # next level: neighbours of non-busy nodes at this depth
        # expand only money/fee-type links; rank: touches >=2 seeds, then whale-side, then the rest
        EXP = {'sol_in', 'sol_out', 'fee_payer', 'delta_in', 'close_in', 'rent_to', 'ata_payer', 'airdrop_signer'}
        touch = collections.defaultdict(set); first_bt = {}; wside = set()
        for r in recs:
            if r['depth'] != depth or r.get('busy') or r.get('err'): continue
            for o, kind, sig, bt, sol in r['nb']:
                if o in seen or kind not in EXP: continue
                touch[o].add(r['addr']); first_bt.setdefault(o, bt)
                if r['addr'] in WH or r.get('wside'): wside.add(o)
        lim = int(os.environ.get(f'CAP_D{depth+1}', '5000'))
        cand = sorted(touch, key=lambda o: (-min(len(touch[o]), 3), o not in wside))[:lim]
        cand = [(o, first_bt[o]) for o in cand]
        own = rpc.accounts([a for a, _ in cand])
        nxt = []
        for a, bt in cand:
            ow = own.get(a)
            seen.add(a)
            if ow is not None and ow[0] != SYS:
                with lock: fo.write(json.dumps(dict(addr=a, depth=depth + 1, kind='program_owned', owner=ow[0], nb=[])) + '\n')
                continue
            nxt.append((a, depth + 1, 'wallet', T_START, now, 'none', CAP))
        # also pick up already-recorded nodes of the next depth
        depth += 1
        level = nxt
        print(f'depth {depth}: {len(level)} new wallets; total seen {len(seen)}', flush=True)
        if not level and not any(r['depth'] == depth for r in recs): break
    print('done', rpc.STATS)


if __name__ == '__main__':
    main()
