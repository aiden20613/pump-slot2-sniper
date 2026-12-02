"""Exit grid on F1 picks from relay TradeEvents (extract.py output), with the engine's outcome() rules:
entry = last trade in exec order with rel <= 2 (+ hole rule), trigger = first trade (rts <= time limit) whose spot price
/ entry >= TP or <= SL (or trailing: peak >= act and price <= peak*(1-trail)), sale = end of the trigger's slot
(fill 'slot', = engine) or the state after the next trade (fill 'next'); no trigger -> last trade <= time limit.
ret = curve sale of the 0.1 SOL position's tokens, fees as recorded, minus 2 x 0.0003 SOL.
Outputs: scratch/exits/paths.pkl (exec-ordered per-mint arrays), scratch/exits/res.parquet (mint x rule x fill)."""
import glob, os, pickle, sys, numpy as np, pandas as pd
from multiprocessing import Pool
S = '/root/.hermes/cache/scratch/exits'
INIT_VSR, INIT_VTR = 30_000_000_000, 1_073_000_000_000_000
HOLE = 0.05e9; SIZE = 0.1; TX = 0.0003

def exec_order(D):
    """D sorted by (rel, recv_ms, seq); port of engine::exec_order (chain within a slot by token reserves)."""
    rel = D.rel.to_numpy(); vtr = D.vtr.to_numpy(); tok = D.tok.to_numpy(); isb = D.isb.to_numpy()
    pre = np.where(isb == 1, vtr + tok, vtr - tok)
    out = []; prev_end = INIT_VTR; s = 0; n_all = len(D)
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
    return D.iloc[out]

def build():
    T = pd.read_parquet(f'{S}/targets.parquet')
    D = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/tr/*.parquet'))], ignore_index=True)
    D = D.drop_duplicates(['mid', 'slot', 'isb', 'sol', 'tok', 'vsr', 'vtr'])   # same event seen in two files/sources
    D = D.merge(T[['mid', 'slot', 'ts']].rename(columns={'slot': 'c_slot', 'ts': 't0'}), on='mid')
    D['rel'] = D.slot - D.c_slot; D['rts'] = D.ets - D.t0.astype(np.int64)
    D = D[(D.rel >= 0) & (D.rts <= 700)]
    D['fee_t'] = np.where(D.fee >= 0, D.fee, 95) + np.where(D.cfee >= 0, D.cfee, 30)
    D['rms'] = D.recv // 1000
    D = D.sort_values(['mid', 'rel', 'rms', 'seq'])
    P = {}
    for mid, g in D.groupby('mid', sort=False):
        g = exec_order(g)
        P[int(mid)] = dict(rel=g.rel.to_numpy(np.int64), rts=g.rts.to_numpy(np.int64), vsr=g.vsr.to_numpy(np.float64),
                           vtr=g.vtr.to_numpy(np.float64), fee=g.fee_t.to_numpy(np.float64), isb=g.isb.to_numpy(),
                           sol=g.sol.to_numpy(np.float64), tok=g.tok.to_numpy(np.float64))
    with open(f'{S}/paths.pkl', 'wb') as fh: pickle.dump(P, fh)
    print('mints with trades', len(P), 'of', len(T), 'rows', len(D))

RULES = []
for tl in (120, 300, 600):
    for tp in (1.3, 1.5, 1.75, 2.0, 2.5, 3.0, np.inf):
        for sl in (0.8, 0.7, 0.6, 0.5, 0.4, 0.0):
            RULES.append(dict(tp=tp, sl=sl, tl=tl, trail=0.0, act=np.inf))
for tl in (300, 600):
    for tr in (0.2, 0.3):
        for sl in (0.8, 0.6):
            RULES.append(dict(tp=np.inf, sl=sl, tl=tl, trail=tr, act=1.3))
def rname(r):
    if r['trail'] > 0: return f"trail{int(r['trail']*100)}@+30 SL{int(round((r['sl']-1)*100))} {r['tl']}s"
    tp = 'none' if np.isinf(r['tp']) else f"+{int(round((r['tp']-1)*100))}"
    sl = 'none' if r['sl'] == 0 else f"{int(round((r['sl']-1)*100))}"
    return f"TP{tp} SL{sl} {r['tl']}s"

def sim_mint(p):
    rel, rts, vsr, vtr, fee = p['rel'], p['rts'], p['vsr'], p['vtr'], p['fee']
    n = len(rel); last2 = np.nonzero(rel <= 2)[0]
    if len(last2): e = last2[-1]; ev, et, ef = vsr[e], vtr[e], fee[e]; nxt = e + 1
    else: ev, et, ef = float(INIT_VSR), float(INIT_VTR), 125.0; nxt = 0
    hole = False
    if nxt < n:
        pv = vsr[nxt] - p['sol'][nxt] if p['isb'][nxt] == 1 else vsr[nxt] + p['sol'][nxt]
        pt = vtr[nxt] + p['tok'][nxt] if p['isb'][nxt] == 1 else vtr[nxt] - p['tok'][nxt]
        if pv > ev + HOLE: hole = True; ev, et = pv, pt
    lam = SIZE * 1e9 / (1 + ef / 1e4); tokens = et - ev * et / (ev + lam)
    def val(i):
        if i is None: x, y, f = ev, et, ef
        else: x, y, f = vsr[i], vtr[i], fee[i]
        return ((x - x * y / (y + tokens)) * (1 - f / 1e4) / 1e9 - SIZE - 2 * TX) / SIZE
    px = (vsr[nxt:] / vtr[nxt:]) / (ev / et); rt = rts[nxt:]
    send = np.searchsorted(rel, rel, 'right') - 1
    runmax = np.maximum.accumulate(px) if len(px) else px
    out = []
    # first trade below -20% (diagnostic for the stop-loss gap)
    b = np.nonzero((px <= 0.8) & (rt <= 120))[0]
    fb = (float(px[b[0]]), float(px[b[0] - 1]) if b[0] > 0 else 1.0, int(rt[b[0]])) if len(b) else (np.nan, np.nan, -1)
    for r in RULES:
        cand = rt <= r['tl']
        hit = cand & ((px >= r['tp']) | (px <= r['sl']))
        if r['trail'] > 0: hit |= cand & (runmax >= r['act']) & (px <= runmax * (1 - r['trail']))
        h = np.nonzero(hit)[0]
        if len(h):
            k = nxt + h[0]; why = 0 if px[h[0]] >= r['tp'] else (1 if px[h[0]] <= r['sl'] else 3)
            ks = send[k]; kn = min(k + 1, n - 1)
            secs = float(np.clip(rts[ks], 0, r['tl']))
            secs_n = float(np.clip(rts[kn], 0, r['tl'] + 60))
            out.append((val(ks), val(kn), why, secs, secs_n, vsr[ks] > 114e9))
        else:
            c = np.nonzero(cand)[0]
            k = nxt + c[-1] if len(c) else None
            v = val(k); out.append((v, v, 2, float(r['tl']), float(r['tl']), (vsr[k] > 114e9) if k is not None else False))
    return out, hole, fb, float(px[rt <= 600].max()) if (rt <= 600).any() else 1.0

def work(items):
    res = []
    for mid, p in items:
        out, hole, fb, pk = sim_mint(p)
        for j, o in enumerate(out): res.append((mid, j) + o)
        res.append((mid, -1, fb[0], fb[1], int(hole), float(fb[2]), pk, False))
    return res

def grid():
    with open(f'{S}/paths.pkl', 'rb') as fh: P = pickle.load(fh)
    items = list(P.items()); chunks = [items[i::16] for i in range(16)]
    with Pool(4) as pool: R = [x for part in pool.map(work, chunks) for x in part]
    df = pd.DataFrame(R, columns=['mid', 'rule', 'ret', 'ret_next', 'why', 'secs', 'secs_next', 'grad'])
    df.to_parquet(f'{S}/res.parquet')
    pd.DataFrame([dict(rule=j, name=rname(r), **r) for j, r in enumerate(RULES)]).to_csv(f'{S}/rules.csv', index=False)
    print('rows', len(df))

if __name__ == '__main__':
    {'build': build, 'grid': grid}[sys.argv[1]]()
