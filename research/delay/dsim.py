"""Delayed entry sim (SIMULATED) on the delay study's relay TradeEvents (cache/tr), same engine rules as exits/sim.py:
paths in exec order; baseline (T=0) = entry after the last trade with rel slot <= 2 (+ hole rule) = stored ret rule.
Delayed T s: entry state = after the last trade with block-time rts < T (never earlier than the slot-2 state), + hole rule
on the next trade; only info up to T is used for the gates:
  g1: price_T >= 0.8 x slot-2 price AND no single slot (rel > 2, rts < T) whose end price fell >= 30% vs the previous slot end
  g2: price_T >= slot-2 price
  g3: none
Exit +30/-20 from the NEW entry, sale at the end of the trigger slot; time limit: 'n' = entry + 120 s, 'c' = create + 120 s.
ret = 0.1 SOL position sale, fees as recorded, minus 2 x 0.0003 SOL (as stored ret).
-> cache/paths.pkl, cache/sim.parquet (mid, T, tl, ret, hold, why[0 tp 1 sl 2 time 4 grad-skip], g1, g2, pr, V)"""
import glob, os, pickle, sys, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, '/root/aiden-bot/research/exits')
from sim import exec_order, INIT_VSR, INIT_VTR, HOLE, SIZE, TX
S = '/root/aiden-bot/research/delay/cache'
TS = (0, 5, 10, 15, 20, 30, 45)

def build_one(g):
    g = exec_order(g)
    return dict(rel=g.rel.to_numpy(np.int64), rts=g.rts.to_numpy(np.int64), vsr=g.vsr.to_numpy(np.float64),
                vtr=g.vtr.to_numpy(np.float64), fee=g.fee_t.to_numpy(np.float64), isb=g.isb.to_numpy(),
                sol=g.sol.to_numpy(np.float64), tok=g.tok.to_numpy(np.float64))

def build():
    T = pd.read_parquet(f'{S}/targets.parquet')
    fs = [f for f in sorted(glob.glob(f'{S}/tr/*.parquet'))]
    D = pd.concat([x for x in (pd.read_parquet(f) for f in fs) if len(x)], ignore_index=True)
    D = D.drop_duplicates(['mid', 'slot', 'isb', 'sol', 'tok', 'vsr', 'vtr'])
    D = D.merge(T[['mid', 'slot', 'ts']].rename(columns={'slot': 'c_slot', 'ts': 't0'}), on='mid')
    D['rel'] = D.slot - D.c_slot; D['rts'] = D.ets - D.t0.astype(np.int64)
    D = D[(D.rel >= 0) & (D.rts <= 175)]
    D['fee_t'] = np.where(D.fee >= 0, D.fee, 95) + np.where(D.cfee >= 0, D.cfee, 30)
    D['rms'] = D.recv // 1000
    D = D.sort_values(['mid', 'rel', 'rms', 'seq'])
    groups = [(int(m), g) for m, g in D.groupby('mid', sort=False)]
    with Pool(8) as pool:
        out = pool.map(build_one, [g for _, g in groups], chunksize=200)
    P = {m: o for (m, _), o in zip(groups, out)}
    with open(f'{S}/paths.pkl', 'wb') as fh: pickle.dump(P, fh)
    print('mints with trades', len(P), 'of', len(T), 'rows', len(D), flush=True)

def sim_mint(p):
    rel, rts, vsr, vtr, fee = p['rel'], p['rts'], p['vsr'], p['vtr'], p['fee']
    n = len(rel); last2 = np.nonzero(rel <= 2)[0]
    if len(last2): e2 = last2[-1]; ev2, et2, ef2 = vsr[e2], vtr[e2], fee[e2]
    else: e2 = -1; ev2, et2, ef2 = float(INIT_VSR), float(INIT_VTR), 125.0
    send = np.searchsorted(rel, rel, 'right') - 1
    p2 = ev2 / et2
    # slot-end prices for rel > 2 (for the single-slot-drop gate)
    se_idx = np.nonzero(np.r_[rel[1:] != rel[:-1], True])[0] if n else np.array([], int)
    se_idx = se_idx[rel[se_idx] > 2]
    se_px = vsr[se_idx] / vtr[se_idx]; prev = np.r_[p2, se_px[:-1]]
    se_drop = se_px / prev <= 0.7; se_rts = rts[se_idx]
    res = []
    for T in TS:
        if T == 0: e = e2; ev, et, ef = ev2, et2, ef2
        else:
            c = np.nonzero(rts < T)[0]
            e = max(e2, c[-1]) if len(c) else e2
            if e >= 0: ev, et, ef = vsr[e], vtr[e], fee[e]
            else: ev, et, ef = ev2, et2, ef2
        nxt = e + 1
        if nxt < n:
            pv = vsr[nxt] - p['sol'][nxt] if p['isb'][nxt] == 1 else vsr[nxt] + p['sol'][nxt]
            pt = vtr[nxt] + p['tok'][nxt] if p['isb'][nxt] == 1 else vtr[nxt] - p['tok'][nxt]
            if pv > ev + HOLE: ev, et = pv, pt
        pr = (ev / et) / p2
        g2 = pr >= 1.0 - 1e-12
        g1 = (pr >= 0.8) and not (se_drop & (se_rts < T)).any() if T > 0 else True
        if T == 0: g2 = True
        grad = ev > 114e9
        lam = SIZE * 1e9 / (1 + ef / 1e4); tokens = et - ev * et / (ev + lam)
        def val(i):
            if i is None: x, y, f = ev, et, ef
            else: x, y, f = vsr[i], vtr[i], fee[i]
            return ((x - x * y / (y + tokens)) * (1 - f / 1e4) / 1e9 - SIZE - 2 * TX) / SIZE
        px = (vsr[nxt:] / vtr[nxt:]) / (ev / et); rt = rts[nxt:]
        for tl in ('n', 'c'):
            if T == 0 and tl == 'c': continue
            lim = T + 120 if tl == 'n' else 120
            if grad: res.append((T, tl, np.nan, 0.0, 4, g1, g2, pr, ev / 1e9)); continue
            cand = rt <= lim
            hit = cand & ((px >= 1.3) | (px <= 0.8))
            h = np.nonzero(hit)[0]
            if len(h):
                k = nxt + h[0]; why = 0 if px[h[0]] >= 1.3 else 1; ks = send[k]
                hold = float(np.clip(rts[ks] - T, 0, lim - T))
                res.append((T, tl, val(ks), hold, why, g1, g2, pr, ev / 1e9))
            else:
                c = np.nonzero(cand)[0]; k = nxt + c[-1] if len(c) else None
                res.append((T, tl, val(k), float(lim - T), 2, g1, g2, pr, ev / 1e9))
    return res

def work(items):
    out = []
    for mid, p in items:
        for r in sim_mint(p): out.append((mid,) + r)
    return out

def sim():
    with open(f'{S}/paths.pkl', 'rb') as fh: P = pickle.load(fh)
    it = list(P.items()); ch = [it[i:i + 500] for i in range(0, len(it), 500)]
    with Pool(8) as pool: rows = [r for o in pool.map(work, ch) for r in o]
    R = pd.DataFrame(rows, columns=['mid', 'T', 'tl', 'ret', 'hold', 'why', 'g1', 'g2', 'pr', 'V'])
    R.to_parquet(f'{S}/sim.parquet'); print('sim rows', len(R), flush=True)

if __name__ == '__main__':
    if 'build' in sys.argv: build()
    if 'sim' in sys.argv: sim()
