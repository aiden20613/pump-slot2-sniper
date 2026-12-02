"""Rug study RPC fetcher (3 free Helius keys via hel.py, cached). Per sample coin:
  M: getSignaturesForAddress(mint) from ~t0+125 back to the create; getTransaction(jsonParsed) for non-curve successful txs
     (all at slot <= create+3, then t<=30 s up to 45 txs, then t<=120 s up to 60 txs)          -> fx_mint.jsonl, fx_tx.jsonl
  K: creator: signatures before the create (limit 100) + the newest 2 prior txs (funding inflow) -> fx_creator.jsonl
  B: slot 0-1 buyers (not creator) top 8 by SOL: signatures before the create (limit 50)        -> fx_buyers.jsonl
usage: fx.py PART [N]   PART in M,K,B (resumable)"""
import os, sys, json, threading, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, numpy as np
sys.path.insert(0, '/root/aiden-bot/research/rugstudy'); import hel
S = '/root/.hermes/cache/scratch/rugstudy'
SM = pd.read_parquet(f'{S}/sample.parquet')
LK = threading.Lock()
def done_set(f, key='mint'):
    s = set()
    if os.path.exists(f):
        for l in open(f):
            try: s.add(json.loads(l)[key])
            except Exception: pass
    return s
def app(f, row):
    with LK:
        open(f, 'a').write(json.dumps(row) + '\n')
TOKP = {'spl-token', 'spl-token-2022'}
def extract(tx, sig, mint):
    m = tx['transaction']['message']; keys = [a['pubkey'] for a in m['accountKeys']]
    signers = [a['pubkey'] for a in m['accountKeys'] if a.get('signer')]
    meta = tx.get('meta') or {}
    own = {}; bal = {}
    for b in (meta.get('preTokenBalances') or []) + (meta.get('postTokenBalances') or []):
        if b.get('mint') == mint: own[keys[b['accountIndex']]] = b.get('owner')
    for b in meta.get('postTokenBalances') or []:
        if b.get('mint') == mint: bal[keys[b['accountIndex']]] = int(b['uiTokenAmount']['amount'])
    pre = {keys[b['accountIndex']]: int(b['uiTokenAmount']['amount']) for b in meta.get('preTokenBalances') or [] if b.get('mint') == mint}
    ins = [(i, None) for i in m['instructions']]
    for ii in meta.get('innerInstructions') or []: ins += [(i, ii['index']) for i in ii['instructions']]
    xf = []; closes = []; burns = []; progs = set(); sol = []; n_ata = 0
    for i, outer in ins:
        progs.add(i.get('programId'))
        p = i.get('parsed')
        if i.get('program') == 'spl-associated-token-account': n_ata += 1
        if i.get('program') == 'system' and isinstance(p, dict) and p.get('type') == 'transfer':
            inf = p['info']; sol.append((inf.get('source'), inf.get('destination'), inf.get('lamports')))
        if i.get('program') not in TOKP or not isinstance(p, dict): continue
        inf = p.get('info', {}); ty = p.get('type')
        if ty in ('transfer', 'transferChecked'):
            src, dst = inf.get('source'), inf.get('destination')
            if ty == 'transferChecked' and inf.get('mint') != mint: continue
            if ty == 'transfer' and src not in own and dst not in own: continue
            amt = int(inf.get('amount') or (inf.get('tokenAmount') or {}).get('amount') or 0)
            xf.append(dict(src_own=own.get(src), dst_own=own.get(dst), auth=inf.get('authority') or inf.get('multisigAuthority'), amt=amt, inner=outer is not None))
        elif ty == 'closeAccount' and inf.get('account') in own:
            closes.append(own.get(inf['account']))
        elif ty in ('burn', 'burnChecked') and (inf.get('mint') == mint or inf.get('account') in own):
            burns.append(int(inf.get('amount') or (inf.get('tokenAmount') or {}).get('amount') or 0))
    pk = [a for a in keys]
    pb = meta.get('preBalances') or []; qb = meta.get('postBalances') or []
    sd = {keys[k]: qb[k] - pb[k] for k in range(min(len(keys), len(pb))) if qb[k] != pb[k]}
    return dict(sig=sig, mint=mint, slot=tx['slot'], bt=tx.get('blockTime'), signer=keys[0], signers=signers, xf=xf, closes=closes, burns=burns,
                pump='6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P' in progs, amm='pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA' in progs,
                progs=sorted(p for p in progs if p), top=[i.get('programId') for i in m['instructions']], n_ata=n_ata, sol=sol[:20],
                sold={k: v for k, v in sd.items() if abs(v) >= 1_000_000} if len(sd) < 60 else {},
                deltas={own.get(k): bal.get(k, 0) - pre.get(k, 0) for k in set(bal) | set(pre) if bal.get(k, 0) != pre.get(k, 0)}, fee=meta.get('fee'))
def gtx(sig):
    return hel.rpc('getTransaction', [sig, {'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 1, 'commitment': 'confirmed'}])
TR = None
def load_tr():
    global TR
    T = pd.read_parquet(f'{S}/trades.parquet', columns=['mint', 'sig', 'slot', 't', 'rel', 'user', 'is_buy', 'sol'])
    T = T[T.mint.isin(set(SM.mint))]
    TR = dict(tuple(T.groupby('mint')))
def do_M(r):
    m = r.mint; g = TR.get(m)
    curve = set(g.sig) if g is not None else set()
    before = None
    if g is not None and len(g):
        gg = g[g.t <= 125]
        if len(gg): before = gg.sig.iloc[-1]
    out = []; pages = 0
    while pages < 5:
        p = {'limit': 1000, 'until': r.csig}
        if before: p['before'] = before
        s = hel.rpc('getSignaturesForAddress', [m, p]); pages += 1
        if s is None: break
        out += [(x['signature'], x['slot'], x['err'] is not None, x.get('blockTime')) for x in s]
        if len(s) < 1000: break
        before = s[-1]['signature']
    t0 = int(r.ts)
    nc = [x for x in out if not x[2] and x[0] not in curve and x[0] != r.csig and (x[3] is None or x[3] - t0 <= 120)]
    nc.sort(key=lambda x: x[1])
    early = [x for x in nc if x[1] <= r.cslot + 3]
    t30 = [x for x in nc if x[1] > r.cslot + 3 and x[3] is not None and x[3] - t0 <= 30]
    t120 = [x for x in nc if x[1] > r.cslot + 3 and x[3] is not None and x[3] - t0 > 30]
    pick = early[:25] + t30[:int(os.environ.get('T30CAP', '10'))]
    n = 0
    for x in pick:
        tx = gtx(x[0])
        if tx is None: continue
        try: row = extract(tx, x[0], m)
        except Exception as e: row = dict(sig=x[0], mint=m, bad=repr(e)[:200])
        row['t'] = (row.get('bt') or t0) - t0; row['rel'] = (row.get('slot') or 0) - int(r.cslot)
        app(f'{S}/fx_tx.jsonl', row); n += 1
    app(f'{S}/fx_mint.jsonl', dict(mint=m, n_sigs=len(out), pages=pages, n_err=sum(1 for x in out if x[2]), n_nc=len(nc), n_early=len(early),
                                   n_t30=len(t30), n_t120=len(t120), fetched=n, first_bt=min([x[3] for x in out if x[3]], default=None)))
    return m, len(out), len(nc), n
def do_K(r):
    c = r.creator; t0 = int(r.ts)
    s = hel.rpc('getSignaturesForAddress', [c, {'limit': 100, 'before': r.csig}])
    if s is None: app(f'{S}/fx_creator.jsonl', dict(mint=r.mint, creator=c, err=True)); return r.mint, 'none'
    ok = [x for x in s if x['err'] is None]
    row = dict(mint=r.mint, creator=c, n_prior=len(s), n_prior_ok=len(ok), oldest_bt=s[-1].get('blockTime') if s else None,
               newest_bt=s[0].get('blockTime') if s else None, t0=t0, fund=[])
    for x in ok[:2]:
        tx = gtx(x['signature'])
        if tx is None: continue
        m = tx['transaction']['message']; keys = [a['pubkey'] for a in m['accountKeys']]
        meta = tx.get('meta') or {}; pb = meta.get('preBalances') or []; qb = meta.get('postBalances') or []
        if c not in keys: continue
        k = keys.index(c); dl = qb[k] - pb[k] if k < len(pb) else None
        # inflow sources: system transfers to c
        src = []
        ins = list(m['instructions'])
        for ii in meta.get('innerInstructions') or []: ins += ii['instructions']
        for i in ins:
            p = i.get('parsed')
            if i.get('program') == 'system' and isinstance(p, dict) and p.get('type') in ('transfer', 'transferWithSeed') and p['info'].get('destination') == c:
                src.append((p['info'].get('source'), p['info'].get('lamports')))
        progs = sorted({i.get('programId') for i in ins if i.get('programId')})
        row['fund'].append(dict(sig=x['signature'], bt=tx.get('blockTime'), slot=tx.get('slot'), delta=dl, signer=keys[0], src=src[:5], progs=progs[:12], n_keys=len(keys)))
    app(f'{S}/fx_creator.jsonl', row)
    return r.mint, len(s)
def do_U(arg):
    r, sellers = arg; out = []
    for w, ssig, st, ssol in sellers:
        s = hel.rpc('getSignaturesForAddress', [w, {'limit': 20, 'before': ssig}])
        if s is None: out.append(dict(w=w, n=None)); continue
        cand = [x for x in s if x['err'] is None and (x.get('blockTime') or 0) >= int(r.ts) - 2][:3]
        got = []
        for x in cand:
            tx = gtx(x['signature'])
            if tx is None: continue
            try: e = extract(tx, x['signature'], r.mint)
            except Exception: continue
            if e['xf'] or e['deltas']:
                got.append(dict(sig=e['sig'], t=(e['bt'] or 0) - int(r.ts), slot=e['slot'], rel=e['slot'] - int(r.cslot), signer=e['signer'], xf=e['xf'], deltas=e['deltas'], pump=e['pump'], progs=e['progs']))
        out.append(dict(w=w, sell_t=st, sell_sol=ssol, n=len(s), n_since_t0=sum(1 for x in s if (x.get('blockTime') or 0) >= int(r.ts) - 2), got=got))
    app(f'{S}/fx_unbought.jsonl', dict(mint=r.mint, sellers=out))
    return r.mint, len(out)
WCACHE = {}
def do_B(arg):
    r, ws = arg; out = []
    for w, sol in ws:
        v = WCACHE.get(w)
        if v is not None and v['n'] >= 50:
            out.append(dict(w=w, sol=sol, n=v['n'], veteran_cached=True)); continue
        s = hel.rpc('getSignaturesForAddress', [w, {'limit': 50, 'before': r.csig}])
        if s is None: out.append(dict(w=w, sol=sol, n=None)); continue
        d = dict(w=w, sol=sol, n=len(s), oldest_bt=s[-1].get('blockTime') if s else None, newest_bt=s[0].get('blockTime') if s else None,
                 n_err=sum(1 for x in s if x['err'] is not None))
        WCACHE[w] = d; out.append(d)
    app(f'{S}/fx_buyers.jsonl', dict(mint=r.mint, t0=int(r.ts), buyers=out))
    return r.mint, len(out)
if __name__ == '__main__':
    part = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else len(SM)
    rows = [r for r in SM.head(N).itertuples()]
    t = time.time()
    if part == 'M':
        load_tr(); dn = done_set(f'{S}/fx_mint.jsonl'); todo = [r for r in rows if r.mint not in dn]; fn = do_M
    elif part == 'K':
        dn = done_set(f'{S}/fx_creator.jsonl'); todo = [r for r in rows if r.mint not in dn]; fn = do_K
    elif part == 'U':
        load_tr(); dn = done_set(f'{S}/fx_unbought.jsonl'); todo = []
        for r in rows:
            if r.mint in dn: continue
            g = TR.get(r.mint)
            if g is None: continue
            g = g[g.t <= 120].sort_values('slot')
            bought = set(g[g.is_buy == 1].user)
            sl = g[(g.is_buy == 0) & (~g.user.isin(bought))]
            if not len(sl): continue
            f = sl.groupby('user').agg(sig=('sig', 'first'), t=('t', 'first'), sol=('sol', 'sum')).sort_values('sol', ascending=False).head(3)
            todo.append((r, [(u, x.sig, int(x.t), round(float(x.sol), 4)) for u, x in f.iterrows()]))
        fn = do_U
    else:
        load_tr(); dn = done_set(f'{S}/fx_buyers.jsonl'); todo = []
        for l in open(f'{S}/fx_buyers.jsonl') if os.path.exists(f'{S}/fx_buyers.jsonl') else []:
            for b in json.loads(l)['buyers']:
                if b.get('n') is not None and not b.get('veteran_cached'): WCACHE[b['w']] = b
        for r in rows:
            if r.mint in dn: continue
            g = TR.get(r.mint)
            if g is None: todo.append((r, [])); continue
            g = g[(g.rel <= 1) & (g.is_buy == 1) & (g.user != r.creator)]
            ws = g.groupby('user').sol.sum().sort_values(ascending=False).head(8)
            todo.append((r, list(zip(ws.index, ws.values.round(4).tolist()))))
        fn = do_B
    print(part, 'todo', len(todo), flush=True)
    with ThreadPoolExecutor(12) as ex:
        for i, res in enumerate(ex.map(fn, todo)):
            if i % 50 == 0:
                lat = hel.ST['lat']; print(i, res, 'calls', hel.ST['calls'], '429', hel.ST['r429'], 'err', hel.ST['err'], 'lat_med', round(float(np.median(lat)), 3) if lat else None, round(time.time() - t), 's', flush=True)
    hel._save(); print('done', hel.ST['calls'], hel.ST['r429'], hel.ST['err'], flush=True)
