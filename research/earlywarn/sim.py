"""Early-warning sell backtest on Aiden's real live trades.
Inputs (scratch/earlywarn): trades.parquet (live rows), curve.parquet (relay TradeEvents of our mints, with wallet+sig),
sigs/<id>.json + txs.jsonl (Helius: non-curve txs of the mint between our buy and our sale).
Rules fire at the first slot S > our buy slot (and < our real sale slot); our sale lands at slot S+d and is priced on the
curve state after the last trade in slots < S+d (exec order). If S+d >= real sale slot, or the stop/TP level was already
crossed before S+d, the real result stands. Net = curve proceeds of our real tokens (fees as recorded) - size - real tx costs.
Outputs: events.parquet (per trade first-fire slots), res.parquet (per trade x rule x d), anchor.txt"""
import json, os, glob, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/earlywarn'
INIT_VTR = 1_073_000_000_000_000; SUPPLY = 1e15
T = pd.read_parquet(f'{S}/trades.parquet'); T = T[T.state == 'closed'].copy()
T['cls'] = np.where(T.ret < -0.4, 'rug', np.where(T.ret > 0, 'win', 'flat'))
J = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    j = json.loads(l); J[j['id']] = j
T['buy_sig'] = T.id.map(lambda i: (J[i].get('fill') or {}).get('signature'))
T['sale_sig'] = T.id.map(lambda i: (J[i].get('sale') or {}).get('signature'))
C = pd.read_parquet(f'{S}/curve.parquet'); GC = dict(tuple(C.groupby('mint')))

def exec_order(D):
    """port of engine::exec_order (chain trades within a slot by token reserves), D sorted by (slot, recv, seq)"""
    rel = D.slot.to_numpy(); vtr = D.vtr.to_numpy(); tok = D.tok.to_numpy(); isb = D.isb.to_numpy()
    pre = np.where(isb == 1, vtr + tok, vtr - tok)
    out = []; s = 0; n_all = len(D); prev_end = INIT_VTR
    while s < n_all:
        e = s
        while e < n_all and rel[e] == rel[s]: e += 1
        g = list(range(s, e))
        if len(g) == 1:
            out.append(s); prev_end = vtr[s]; s = e; continue
        posts = [vtr[i] for i in g]; pres = [pre[i] for i in g]; n = len(g); seen = [False] * n; pieces = []
        heads = [k for k in range(n) if pres[k] not in posts] + list(range(n))
        for h in heads:
            if seen[h]: continue
            piece = []; cur = h
            while cur is not None:
                if seen[cur]: break
                seen[cur] = True; piece.append(cur)
                cur = next((k for k in range(n) if pres[k] == posts[cur] and not seen[k]), None)
            pieces.append(piece)
        if len(pieces) == 1: order = pieces[0]
        else:
            order = []; at = prev_end
            while pieces:
                j = min(range(len(pieces)), key=lambda pi: (abs(int(pres[pieces[pi][0]]) - int(at)), pi))
                p = pieces.pop(j); at = posts[p[-1]]; order.extend(p)
        prev_end = posts[order[-1]]; out.extend(g[k] for k in order); s = e
    return D.iloc[out].reset_index(drop=True)

# fetched txs
TX = {}
for fx in (f'{S}/txs.jsonl', f'{S}/txs2.jsonl'):
    if os.path.exists(fx):
        for l in open(fx):
            r = json.loads(l); TX[r['sig']] = r

def proceeds(vsr, vtr, fee, tok):
    return (vsr * tok / (vtr + tok)) * (1 - fee / 1e4) / 1e9

RULES = ['W1', 'W2_0.5', 'W2_1', 'W2_2', 'W3', 'W4', 'W1|W4', 'W3|W4', 'W1p', 'W2_0.5p', 'W2_1p', 'W2_2p', 'W3p', 'W1p|W4', 'W2_1p|W4', 'SKIP_W1', 'SKIP_W2_0.5', 'SKIP_W2_1', 'SKIP_W2_2', 'SKIP_W3']
DS = [1, 2, 3, 5]
ev_rows = []; res = []; anchor = []
for r in T.itertuples():
    fsig = f'{S}/sigs/{r.id}.json'
    g = GC[r.mint].sort_values(['slot', 'recv', 'seq'])
    g = exec_order(g)
    g['fee_t'] = np.where(g.fee >= 0, g.fee, 95) + np.where(g.cfee >= 0, g.cfee, 30)
    ib = np.nonzero((g.sig == r.buy_sig).to_numpy())[0]
    isl = np.nonzero((g.sig == r.sale_sig).to_numpy() & (g.isb == 0).to_numpy())[0]
    me = g.user.iloc[ib[0]] if len(ib) else None
    buy_slot = int(r.buy_slot); sale_slot = int(r.sale_slot)
    sl = g.slot.to_numpy(); vsr = g.vsr.to_numpy(np.float64); vtr = g.vtr.to_numpy(np.float64); fee = g.fee_t.to_numpy(np.float64)
    px = vsr / vtr
    # entry reference: curve state right after our buy (or after last trade in buy slot)
    if len(ib): e = ib[0]
    else:
        k = np.nonzero(sl <= buy_slot)[0]; e = k[-1] if len(k) else 0
    pe = px[e] if len(px) else np.nan
    # anchor: model proceeds at the state just before our sale vs real proceeds
    if len(isl) and isl[0] > 0:
        k = isl[0] - 1
        anchor.append((r.id, r.proceeds, proceeds(vsr[k], vtr[k], fee[k], r.tokens)))
    # dump start: first trade after our buy with price <= 0.8 x entry (the stop level)
    after = np.arange(len(g)) > e
    dmp = np.nonzero(after & (px <= 0.8 * pe))[0]
    dump_slot = int(sl[dmp[0]]) if len(dmp) else None
    tpk = np.nonzero(after & (px >= 1.3 * pe))[0]
    # curve buyers (for "never bought") and slot 0-1 buyers
    isb = g.isb.to_numpy(); users = g.user.to_numpy(); rel = sl - int(r.c_slot)
    first_buy = {}
    for u, s_, b in zip(users, sl, isb):
        if b == 1 and u not in first_buy: first_buy[u] = s_
    early = set(users[(rel <= 1) & (isb == 1)]) | {r.creator}
    # completeness of the RPC fetch (same candidate set as fetch.py: pre-buy all, post-buy first MAXPOST up to useful end)
    have = os.path.exists(fsig) and os.path.exists(fsig.replace('.json', '.meta')); complete = False; n_cand = 0; n_pump_missing = 0; xfers = []; closes = 0; trunc = False
    if have:
        sg = json.load(open(fsig)); meta = json.load(open(fsig.replace('.json', '.meta'))); cs = set(g.sig); end = meta['end']; trunc = meta['trunc']
        cand = sorted([x for x in sg if not x['err'] and x['sig'] not in cs and int(r.c_slot) <= x['slot'] <= end], key=lambda x: x['slot'])
        allc = cand
        for mp in (meta.get('maxpost', 40), 20):
            cand = [x for x in allc if x['slot'] < buy_slot] + [x for x in allc if x['slot'] >= buy_slot][:mp]
            complete = all(x['sig'] in TX for x in cand)
            if complete: break
        trunc = trunc and True; trunc = sum(1 for x in allc if x['slot'] >= buy_slot) > mp
        n_cand = len(cand)
        for x in cand:
            t = TX.get(x['sig'])
            if not t or 'xf' not in t: continue
            if t['pump']: n_pump_missing += 1; continue
            closes += len(t['closes'])
            for f in t['xf']:
                src = f['src_own'] or f['auth'] or f['src']; dst = f['dst_own'] or f['dst']
                if src == dst or f['amt'] <= 0: continue
                xfers.append(dict(slot=t['slot'], bt=t['bt'], src=src, dst=dst, amt=f['amt'], sig=t['sig']))
    xf = pd.DataFrame(xfers, columns=['slot', 'bt', 'src', 'dst', 'amt', 'sig'])
    if len(xf):
        xf['new'] = [not (d in first_buy and first_buy[d] <= s_) and d != me for d, s_ in zip(xf.dst, xf.slot)]
        xf['from_early'] = xf.src.isin(early)
    else:
        xf['new'] = []; xf['from_early'] = []
    nx = xf[xf['new'].astype(bool)] if len(xf) else xf
    sets = {'W1': nx, 'W2_0.5': nx[nx['amt'] >= 0.005 * SUPPLY], 'W2_1': nx[nx['amt'] >= 0.01 * SUPPLY], 'W2_2': nx[nx['amt'] >= 0.02 * SUPPLY], 'W3': nx[nx['from_early'].astype(bool)]}
    cs_ = g[(g.isb == 0) & (g.user == r.creator)]
    fire = {}; pre_hit = {}
    for k, x in sets.items():
        post = [int(v) for v in x['slot'] if buy_slot < v < sale_slot]
        fire[k] = min(post) if post else None
        pre_hit[k] = bool((x['slot'] < buy_slot).any())
        fire[k + 'p'] = buy_slot if pre_hit[k] else fire[k]      # pre-buy transfers noticed right after our buy
    post = [int(v) for v in cs_.slot if buy_slot < v < sale_slot]; fire['W4'] = min(post) if post else None
    for a, b in (('W1|W4', ('W1', 'W4')), ('W3|W4', ('W3', 'W4')), ('W1p|W4', ('W1p', 'W4')), ('W2_1p|W4', ('W2_1p', 'W4'))):
        v = [fire[k] for k in b if fire[k] is not None]; fire[a] = min(v) if v else None
    xa = xf[(xf.slot > buy_slot) & (xf.slot < sale_slot)]; xp = xf[xf.slot < buy_slot]
    ev_rows.append(dict(id=r.id, mint=r.mint, cls=r.cls, have=have, complete=complete, trunc=trunc, n_cand=n_cand, n_pump_missing=n_pump_missing,
                        n_xf=len(xa), n_xf_new=int(xa['new'].sum()) if len(xa) else 0, n_xf_pre=len(xp), n_xf_pre_new=int(xp['new'].sum()) if len(xp) else 0, closes=closes,
                        buy_slot=buy_slot, sale_slot=sale_slot, c_slot=int(r.c_slot), dump_slot=dump_slot, me=me, anchor_ok=len(ib) > 0 and len(isl) > 0,
                        **{f'f_{k}': v for k, v in fire.items()}, **{f'pre_{k}': v for k, v in pre_hit.items()}))
    base = dict(id=r.id, cls=r.cls, size=r.size, net=r.net, ret=r.ret, closed_at=r.closed_at, opened_at=r.opened_at, have=have and complete)
    tx_sol = (r.tx_costs or 0) / 1e9
    for k in RULES:
        if k.startswith('SKIP'):
            hit = pre_hit[k[5:]]
            res.append(dict(base, rule=k, d=0, fired=hit, used=hit, net_w=0.0 if hit else r.net, land=None, before_dump=True if hit else None)); continue
        for d in DS:
            s0 = fire[k]; out = dict(base, rule=k, d=d, fired=s0 is not None, used=False, net_w=r.net, land=None)
            if s0 is not None:
                L = s0 + d
                pre = np.nonzero(after & (sl < L))[0]
                crossed = len(pre) and ((px[pre] <= 0.8 * pe).any() or (px[pre] >= 1.3 * pe).any())
                if L < sale_slot and not crossed:
                    k2 = pre[-1] if len(pre) else e
                    nw = proceeds(vsr[k2], vtr[k2], fee[k2], r.tokens) - r.size - tx_sol
                    out.update(used=True, net_w=nw, land=L, before_dump=(dump_slot is None or L < dump_slot))
                elif crossed: out.update(late='stop/tp first')
            res.append(out)
E = pd.DataFrame(ev_rows); R = pd.DataFrame(res)
E.to_parquet(f'{S}/events.parquet'); R.to_parquet(f'{S}/res.parquet')
A = pd.DataFrame(anchor, columns=['id', 'real', 'model'])
A['ratio'] = A.real / A.model
with open(f'{S}/anchor.txt', 'w') as fh:
    fh.write(f'anchor: {len(A)} trades with our buy+sale found in relay; real/model proceeds median {A.ratio.median():.4f}, '
             f'p10 {A.ratio.quantile(.1):.4f}, p90 {A.ratio.quantile(.9):.4f}, within 1%: {(abs(A.ratio - 1) < 0.01).mean():.3f}\n')
print(open(f'{S}/anchor.txt').read())
print(E.groupby('cls')[['have', 'complete']].sum())
