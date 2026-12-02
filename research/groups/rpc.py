"""Helius tracing (read-only, cached). For each (wallet, t0, t_rug, kind) task:
 getSignaturesForAddress(limit 100) -> up to 2 txs before t0 (newest first) to find the funding inflow (system transfer to w, and token transfer to w),
 and for kind=='creator' up to 2 txs after t_rug to find where SOL went. Hard cap on calls. Never prints the key."""
import os, sys, json, time, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
S = '/root/.hermes/cache/scratch/groups'
KEY = [l.split('=', 1)[1].strip().strip('"') for l in open('/root/aiden-bot/.env') if l.startswith('HELIUS_API_KEY=')][0]
URL = 'https://mainnet.helius-rpc.com/?api-key=' + KEY
CAP = int(os.environ.get('CAP', '2900')); CALLS = [0]; LOCK = threading.Lock()
CACHE_F = f'{S}/rpc_cache.jsonl'; CACHE = {}
if os.path.exists(CACHE_F):
    for l in open(CACHE_F):
        r = json.loads(l); CACHE[r['k']] = r['v']
def call(method, params):
    k = method + json.dumps(params)
    if k in CACHE: return CACHE[k]
    with LOCK:
        if CALLS[0] >= CAP: return None
        CALLS[0] += 1
    for a in range(4):
        try:
            req = urllib.request.Request(URL, json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=params)).encode(), {'Content-Type': 'application/json'})
            v = json.loads(urllib.request.urlopen(req, timeout=30).read()).get('result')
            with LOCK:
                CACHE[k] = v; open(CACHE_F, 'a').write(json.dumps(dict(k=k, v=v)) + '\n')
            return v
        except Exception as e:
            time.sleep(1.5 * (a + 1))
    return None
PUMP = {'6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P', 'pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA'}
def flows(tx, w):
    if not tx: return None
    keys = [a['pubkey'] if isinstance(a, dict) else a for a in tx['transaction']['message']['accountKeys']]
    ins = list(tx['transaction']['message']['instructions'])
    for ii in (tx.get('meta') or {}).get('innerInstructions') or []: ins += ii['instructions']
    sin, sout, tin = [], [], []
    for i in ins:
        p = i.get('parsed')
        if not isinstance(p, dict): continue
        inf = p.get('info', {}); ty = p.get('type')
        if i.get('program') == 'system' and ty in ('transfer', 'transferWithSeed', 'createAccount'):
            src = inf.get('source'); dst = inf.get('destination') or inf.get('newAccount'); lam = inf.get('lamports', 0)
            if dst == w and src != w: sin.append((src, lam / 1e9))
            if src == w and dst != w: sout.append((dst, lam / 1e9))
        if i.get('program') == 'spl-token' and ty in ('transfer', 'transferChecked'):
            tin.append((inf.get('authority') or inf.get('multisigAuthority'), inf.get('destination')))
    # token transfers TO w: destination token account owned by w (from postTokenBalances)
    own = {}
    for b in (tx.get('meta') or {}).get('postTokenBalances') or []:
        own[keys[b['accountIndex']]] = b.get('owner')
    tin = [a for a, d in tin if own.get(d) == w and a != w]
    return dict(sin=sin, sout=sout, tin=tin, pump=bool(PUMP & set(keys)), signer=keys[0], bt=tx.get('blockTime'))
def task(t):
    w, t0, trug, kind = t['wallet'], t['t0'], t['trug'], t['kind']
    sigs = call('getSignaturesForAddress', [w, {'limit': 15, 'before': t['before_sig']}])
    if sigs is None: return dict(wallet=w, kind=kind, err='nosigs')
    n = len(sigs); oldest = sigs[-1]['blockTime'] if sigs else None
    before = [s for s in sigs if not s.get('err')]
    after = []
    if kind == 'creator' and t.get('after_sig') and t.get('rug'):
        a = call('getSignaturesForAddress', [w, {'limit': 25, 'before': t['after_sig']}]) or []
        after = [s for s in a if s.get('blockTime') and s['blockTime'] >= trug and not s.get('err')][::-1]
        out_after_n = len(after)
    out = dict(wallet=w, kind=kind, t0=t0, n_sigs=n, full_hist=n < 15, oldest=oldest, n_before=len(before), n_after=len(after), mint=t['mint'])
    fund = None; tok = None; k = 0
    for s in before[:4]:
        if k >= (3 if kind == 'creator' else 2): break
        f = flows(call('getTransaction', [s['signature'], {'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 0}]), w); k += 1
        if not f: continue
        if f['sin'] and not fund:
            src, amt = max(f['sin'], key=lambda x: x[1])
            if amt >= 0.01: fund = (src, amt, f['bt']); out['fund_sig_signer'] = f['signer']
        if f['tin'] and not tok: tok = (f['tin'][0], f['bt'])
        if fund and (tok or kind != 'seller'): break
    if fund: out.update(funder=fund[0], fund_sol=fund[1], fund_dt=t0 - fund[2] if fund[2] else None)
    if tok: out.update(tok_from=tok[0], tok_dt=t0 - tok[1] if tok[1] else None)
    if kind == 'creator':
        k = 0
        for s in after[:4]:
            if k >= 1: break
            f = flows(call('getTransaction', [s['signature'], {'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 0}]), w)
            if not f or f['pump']: continue
            k += 1
            if f['sout']:
                d, amt = max(f['sout'], key=lambda x: x[1])
                if amt >= 0.01: out.update(sent_to=d, sent_sol=amt, sent_dt=(f['bt'] or 0) - t0); break
    return out
if __name__ == '__main__':
    T = pd.read_parquet(sys.argv[1]).to_dict('records'); outf = sys.argv[2]
    done = set()
    if os.path.exists(outf):
        for l in open(outf): r = json.loads(l); done.add((r['wallet'], r['kind']))
    T = [t for t in T if (t['wallet'], t['kind']) not in done]
    print('tasks', len(T), 'cached', len(CACHE), flush=True)
    with ThreadPoolExecutor(4) as ex, open(outf, 'a') as fo:
        for i, r in enumerate(ex.map(task, T)):
            fo.write(json.dumps(r) + '\n'); fo.flush()
            if i % 50 == 0: print(i, CALLS[0], flush=True)
    print('calls', CALLS[0])
