"""Per live trade: mint signatures from our sale back to launch (getSignaturesForAddress paged), then getTransaction(jsonParsed)
for every successful sig that is NOT a curve trade in the relay recordings. Extracts token transfers / closeAccount / burns of the mint.
Resumable: sigs/<id>.json, txs.jsonl (one compact row per fetched tx). usage: fetch.py ids_file"""
import os, sys, json, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, rpc
S = '/root/.hermes/cache/scratch/earlywarn'
os.makedirs(f'{S}/sigs', exist_ok=True)
T = pd.read_parquet(f'{S}/trades.parquet').set_index('id')
C = pd.read_parquet(f'{S}/curve.parquet', columns=['mint', 'sig', 'slot', 'vsr', 'vtr'])
CURVE = C.groupby('mint').sig.agg(set).to_dict()
GC = dict(tuple(C.groupby('mint')))
MAXPOST = int(os.environ.get('MAXPOST', '40'))
def useful_end(r, buy_sig):
    # first slot after our buy where the curve price crosses the stop (-20%) or TP (+30%): the real exit is under way from there
    g = GC.get(r.mint)
    if g is None: return int(r.sale_slot)
    g = g.sort_values('slot'); px = (g.vsr / g.vtr).to_numpy(); sl = g.slot.to_numpy()
    ib = np.nonzero((g.sig == buy_sig).to_numpy())[0]
    if not len(ib): return int(r.sale_slot)
    pe = px[ib[0]]; k = np.nonzero((np.arange(len(g)) > ib[0]) & ((px <= 0.8 * pe) | (px >= 1.3 * pe)))[0]
    return min(int(r.sale_slot), int(sl[k[0]]) + 1) if len(k) else int(r.sale_slot)
SALE = {}; BUY = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    j = json.loads(l)
    if j['id'] in T.index and j.get('sale'): SALE[j['id']] = j['sale'].get('signature'); BUY[j['id']] = (j.get('fill') or {}).get('signature')
TXF = os.environ.get('TXF', f'{S}/txs.jsonl'); DONE = set(); LK = threading.Lock()
for fx in (f'{S}/txs.jsonl', f'{S}/txs2.jsonl'):
    if os.path.exists(fx):
        for l in open(fx): DONE.add(json.loads(l)['sig'])
TOKP = {'spl-token', 'spl-token-2022'}
def extract(tx, sig, mint):
    m = tx['transaction']['message']; keys = [a['pubkey'] for a in m['accountKeys']]
    meta = tx.get('meta') or {}
    own = {}; bal = {}
    for b in (meta.get('preTokenBalances') or []) + (meta.get('postTokenBalances') or []):
        if b.get('mint') == mint: own[keys[b['accountIndex']]] = b.get('owner')
    for b in meta.get('postTokenBalances') or []:
        if b.get('mint') == mint: bal[keys[b['accountIndex']]] = int(b['uiTokenAmount']['amount'])
    pre = {keys[b['accountIndex']]: int(b['uiTokenAmount']['amount']) for b in meta.get('preTokenBalances') or [] if b.get('mint') == mint}
    ins = [(i, None) for i in m['instructions']]
    for ii in meta.get('innerInstructions') or []: ins += [(i, ii['index']) for i in ii['instructions']]
    xf = []; closes = []; burns = []; progs = set()
    for i, outer in ins:
        progs.add(i.get('programId'))
        p = i.get('parsed')
        if i.get('program') not in TOKP or not isinstance(p, dict): continue
        inf = p.get('info', {}); ty = p.get('type')
        if ty in ('transfer', 'transferChecked'):
            src, dst = inf.get('source'), inf.get('destination')
            if ty == 'transferChecked' and inf.get('mint') != mint: continue
            if ty == 'transfer' and src not in own and dst not in own: continue
            amt = int(inf.get('amount') or (inf.get('tokenAmount') or {}).get('amount') or 0)
            xf.append(dict(src=src, dst=dst, src_own=own.get(src), dst_own=own.get(dst), auth=inf.get('authority') or inf.get('multisigAuthority'), amt=amt, inner=outer is not None))
        elif ty == 'closeAccount' and inf.get('account') in own:
            closes.append(dict(acct=inf['account'], owner=own.get(inf['account'])))
        elif ty in ('burn', 'burnChecked') and (inf.get('mint') == mint or inf.get('account') in own):
            burns.append(dict(acct=inf.get('account'), amt=int(inf.get('amount') or (inf.get('tokenAmount') or {}).get('amount') or 0)))
    return dict(sig=sig, mint=mint, slot=tx['slot'], bt=tx.get('blockTime'), signer=keys[0], xf=xf, closes=closes, burns=burns,
                pump='6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P' in progs, progs=sorted(p for p in progs if p), err=meta.get('err'),
                deltas={own.get(k): bal.get(k, 0) - pre.get(k, 0) for k in set(bal) | set(pre) if bal.get(k, 0) != pre.get(k, 0)})
def sigs_for(tid):
    f = f'{S}/sigs/{tid}.json'
    if os.path.exists(f): return json.load(open(f))
    r = T.loc[tid]; before = SALE.get(tid); out = []
    for page in range(8):
        p = {'limit': 1000}
        if before: p['before'] = before
        s = rpc.call('getSignaturesForAddress', [r.mint, p])
        if s is None: return None
        out += [dict(sig=x['signature'], slot=x['slot'], err=x['err'] is not None, bt=x.get('blockTime')) for x in s]
        if len(s) < 1000 or s[-1]['slot'] < r.c_slot: break
        before = s[-1]['signature']
    json.dump(out, open(f, 'w')); return out
def do(tid):
    r = T.loc[tid]
    try:
        s = sigs_for(tid)
        if s is None: return tid, 'nosigs'
        cs = CURVE.get(r.mint, set())
        end = useful_end(r, BUY.get(tid))
        cand = sorted([x for x in s if not x['err'] and x['sig'] not in cs and r.c_slot <= x['slot'] <= end], key=lambda x: x['slot'])
        pre = [x for x in cand if x['slot'] < r.buy_slot]; post = [x for x in cand if x['slot'] >= r.buy_slot]
        cand = pre + post[:MAXPOST]
        json.dump(dict(end=end, n_pre=len(pre), n_post=len(post), trunc=len(post) > MAXPOST, maxpost=MAXPOST), open(f'{S}/sigs/{tid}.meta', 'w'))
        n = 0
        for x in cand:
            if x['sig'] in DONE: continue
            tx = rpc.call('getTransaction', [x['sig'], {'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 1, 'commitment': 'confirmed'}])
            if tx is None: continue
            try: row = extract(tx, x['sig'], r.mint)
            except Exception as e:
                row = dict(sig=x['sig'], mint=r.mint, slot=tx.get('slot'), bad=repr(e)[:200], version=tx.get('version'))
                open(f'{S}/badtx.jsonl', 'a').write(json.dumps(tx)[:200000] + '\n')
            n += 1
            with LK:
                DONE.add(x['sig']); open(TXF, 'a').write(json.dumps(row) + '\n')
        return tid, len(s), len(cand), n
    except Exception as e:
        return tid, 'EXC ' + repr(e)[:200]
if __name__ == '__main__':
    ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    with ThreadPoolExecutor(4) as ex:
        for res in ex.map(do, ids): print(res, rpc.STATE['calls'], flush=True)
    rpc._save()
