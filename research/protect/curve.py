"""Curve data + labels + 'sell right after buying' pricing for live trades in the recorder window.
Inputs: scratch/protect/tr/*.parquet (extract.py), trades.parquet, rec.parquet, fac/labels.parquet (<= 29 Nov), data-rugrec creates, outcomes.
Outputs: scratch/protect/curve.parquet, lab30.parquet (labels for trades not in labels.parquet, same rules as labels.py), anchor line.
Provides price_at(trade, fire_abs, d) used by eval.py (import)."""
import glob, json, gzip, os, numpy as np, pandas as pd
P = '/root/.hermes/cache/scratch/protect'
INIT_VTR = 1_073_000_000_000_000

def exec_order(D):
    """port of engine::exec_order (copy of research/earlywarn/sim.py), D sorted by (slot, recv, seq)"""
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

def proceeds(vsr, vtr, fee, tok):
    return (vsr * tok / (vtr + tok)) * (1 - fee / 1e4) / 1e9

def load_curves():
    D = pd.concat([d for d in (pd.read_parquet(f) for f in sorted(glob.glob(f'{P}/tr/*.parquet'))) if len(d)], ignore_index=True)
    D = D.drop_duplicates(['sig', 'mint', 'isb', 'sol', 'tok', 'vsr', 'vtr'])
    for c in ('vsr', 'vtr', 'tok', 'sol'): D[c] = D[c].astype(np.float64)
    D = D.sort_values(['mint', 'slot', 'recv', 'seq']).reset_index(drop=True)
    G = {}
    for m, g in D.groupby('mint', sort=False):
        g = exec_order(g.reset_index(drop=True))
        g['fee_t'] = np.where(g.fee >= 0, g.fee, 95) + np.where(g.cfee >= 0, g.cfee, 30)
        G[m] = g
    return G

class Pricer:
    def __init__(self, G):
        self.G = G
    def setup(self, r):
        """per trade: curve arrays, entry index, buyer first-buy slots."""
        g = self.G.get(r.mint)
        if g is None or not len(g): return None
        sl = g.slot.to_numpy(); px = g.vsr.to_numpy() / g.vtr.to_numpy()
        ib = np.nonzero((g.sig == r.buy_sig).to_numpy())[0]
        if len(ib): e = ib[-1]
        else:
            k = np.nonzero(sl <= r.buy_slot)[0]; e = k[-1] if len(k) else 0
        first_buy = {}
        for u, s_, b in zip(g.user.to_numpy(), sl, g.isb.to_numpy()):
            if b == 1 and u not in first_buy: first_buy[u] = s_
        me = g.user.iloc[ib[0]] if len(ib) else None
        return dict(g=g, sl=sl, px=px, e=e, pe=px[e], first_buy=first_buy, me=me, recv=g.recv.to_numpy() / 1e6)
    def sell_at(self, r, st, fire_abs, d=2):
        """our sale lands at slot S + d, S = last slot of this coin seen on the feed by fire_abs (>= our buy slot).
        Returns (net, used). Real result stands if L >= real sale slot or the stop/TP level was crossed before L."""
        if st is None or fire_abs is None or not np.isfinite(fire_abs): return r.net, False
        sl = st['sl']; px = st['px']; e = st['e']; pe = st['pe']
        k = np.nonzero(st['recv'] <= fire_abs)[0]
        S = max(int(sl[k[-1]]) if len(k) else int(r.buy_slot), int(r.buy_slot))
        L = S + d
        if r.sale_slot is None or L >= r.sale_slot: return r.net, False
        after = np.arange(len(sl)) > e
        pre = np.nonzero(after & (sl < L))[0]
        if len(pre) and ((px[pre] <= 0.8 * pe).any() or (px[pre] >= 1.3 * pe).any()): return r.net, False
        k2 = pre[-1] if len(pre) else e
        g = st['g']
        nw = proceeds(g.vsr.iloc[k2], g.vtr.iloc[k2], g.fee_t.iloc[k2], float(r.tokens)) - r.size - (r.tx_costs or 0) / 1e9
        return float(nw), True
    def anchor(self, r, st):
        if st is None: return None
        g = st['g']; isl = np.nonzero((g.sig == r.sale_sig).to_numpy() & (g.isb == 0).to_numpy())[0]
        if not len(isl) or isl[0] == 0 or not r.proceeds: return None
        k = isl[0] - 1
        return r.proceeds / proceeds(g.vsr.iloc[k], g.vtr.iloc[k], g.fee_t.iloc[k], float(r.tokens))

def label_types(G, T, creators, launch_ts, rug_ret):
    """labels.py rules (copy) on our own curve rows (first 150 s) for mints with rug_ret < -0.4."""
    out = {}
    for r in T.itertuples():
        m = r.mint; g = G.get(m)
        rr = rug_ret.get(m)
        if rr is None or not np.isfinite(rr): out[m] = None; continue
        if rr >= -0.4: out[m] = ('not_rug', None); continue
        if g is None: out[m] = ('other_rug', 'O'); continue
        g = g.sort_values(['slot', 'recv', 'seq']); c = creators.get(m)
        t = (g.ets - launch_ts[m]).to_numpy(); keep = t <= 150; g = g[keep]; t = t[keep]
        users = g.user.to_numpy(object); ib = g.isb.to_numpy(); rel = (g.slot - r.c_slot).to_numpy(); slot = g.slot.to_numpy(); sol = g.sol.to_numpy() / 1e9
        px = (g.vsr / g.vtr).to_numpy()
        role = {}; role2 = {}
        for u, b, rl in zip(users, ib, rel):
            if u in role: continue
            role[u] = 'creator' if u == c else ('unbought' if not b else ('b01' if rl <= 1 else ('b2' if rl == 2 else 'late')))
            role2[u] = 'dev' if u == c else ('unb' if not b else ('s01' if rl <= 1 else 'late'))
        d = {}
        pre = rel <= 2
        ok = pre.any()
        if ok:
            pe = px[pre][-1]; post = (rel > 2) & (t <= 120)
            ok = post.any()
        if ok:
            x = px[post] / pe; k = np.nonzero(x <= 0.8)[0]; ok = len(k) > 0
        if ok:
            cslot = slot[post][k[0]]; sell = ib == 0
            win = sell & (slot >= cslot - 3) & (slot <= cslot); trig = sell & (slot == cslot); tot = sol[win].sum()
            rw = np.array([role[u] for u in users]); r2 = np.array([role2[u] for u in users])
            for ro in ('creator', 'b01', 'unbought'):
                d[f'h_{ro}'] = sol[win & (rw == ro)].sum() / tot if tot > 0 else np.nan
            d['trig_share'] = sol[trig].sum() / tot if tot else np.nan
            d['trig_crew'] = len(set(users[trig & np.isin(r2, ['dev', 's01', 'unb'])]))
            coord = (d['trig_crew'] >= 3) and (d['trig_share'] >= 0.6)
        else:
            coord = False
        u = d.get('h_unbought'); dv = d.get('h_creator'); b = d.get('h_b01')
        u = 0 if u is None or u != u else u; dv = 0 if dv is None or dv != dv else dv; b = 0 if b is None or b != b else b
        crew = dv + b + u
        if coord and crew >= 0.7 and u >= 0.3: ty = 'F1'
        elif coord and crew >= 0.7: ty = 'F2'
        elif dv >= 0.5: ty = 'D'
        elif b >= 0.5: ty = 'S'
        elif u >= 0.5: ty = 'F1'   # U merged into F1
        else: ty = 'O'
        out[m] = ('factory' if ty in ('F1', 'F2') else 'other_rug', ty)
    return out
