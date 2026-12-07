"""I1 LATE-FILL target + I2 curve milestones, per launch, from our own relay TradeEvents (xall.py -> cache/tr).
Engine rules as exits3/sim3.py (exec order, fill = end of the trigger slot, hole rule, fees as recorded, 0.1 SOL, 2 x 0.0003 SOL):
  ret2 = entry after the last trade with rel slot <= 2 (= our real fill), +30/-20, time limit 120 s after launch  (gate vs stored ret)
  ret3 = entry after the last trade with rel slot <= 3 (ONE SLOT LATER), same exits, priced from that later entry
  t5/t20/t50 = seconds after create when the curve first held >= 5/20/50 real SOL (vsr - 30 SOL), NaN if not within 130 s
  peak = max real SOL in curve within 130 s
usage: sim_l3.py DAY [DAY ...] (NP-process pool) -> cache/sim/<day>.parquet (mid, ntr, ret2, ret3, secs3, t5, t20, t50, peak)
"""
import glob, os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, '/root/aiden-bot/research/exits')
from sim import exec_order, INIT_VSR, INIT_VTR, HOLE, SIZE, TX
S = '/root/aiden-bot/research/skidea/cache'
TP, SL, HOLD = 0.30, 0.20, 120

def sim_entry(p, E):
    rel, rts, vsr, vtr, fee = p['rel'], p['rts'], p['vsr'], p['vtr'], p['fee']
    n = len(rel); lastE = np.nonzero(rel <= E)[0]
    if len(lastE): e = lastE[-1]; ev, et, ef = vsr[e], vtr[e], fee[e]; nxt = e + 1
    else: ev, et, ef = float(INIT_VSR), float(INIT_VTR), 125.0; nxt = 0
    if nxt < n:
        pv = vsr[nxt] - p['sol'][nxt] if p['isb'][nxt] == 1 else vsr[nxt] + p['sol'][nxt]
        pt = vtr[nxt] + p['tok'][nxt] if p['isb'][nxt] == 1 else vtr[nxt] - p['tok'][nxt]
        if pv > ev + HOLE: ev, et = pv, pt
    lam = SIZE * 1e9 / (1 + ef / 1e4); tokens = et - ev * et / (ev + lam)
    def val(i):
        if i is None: x, y, f = ev, et, ef
        else: x, y, f = vsr[i], vtr[i], fee[i]
        return ((x - x * y / (y + tokens)) * (1 - f / 1e4) / 1e9 - SIZE - 2 * TX) / SIZE
    px = (vsr[nxt:] / vtr[nxt:]) / (ev / et); rt = rts[nxt:]
    cand = rt <= HOLD; c = np.nonzero(cand)[0]
    w = np.nonzero(cand & ((px >= 1 + TP) | (px <= 1 - SL)))[0]
    if len(w):
        send = np.searchsorted(rel, rel[nxt + w[0]], 'right') - 1
        return val(send), float(np.clip(rts[send], 0, HOLD))
    if len(c): return val(nxt + c[-1]), float(HOLD)
    return val(None), float(HOLD)

def miles(p):
    sol = p['vsr'] / 1e9 - 30.0; rts = p['rts']; out = []
    for x in (5, 20, 50):
        w = np.nonzero(sol >= x)[0]; out.append(float(max(rts[w[0]], 0)) if len(w) else np.nan)
    return out + [float(sol.max()) if len(sol) else 0.0]

def day_job(day):
    out = f'{S}/sim/{day}.parquet'
    if os.path.exists(out): return day, 'skip'
    T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'slot', 'ts', 'day'])
    T = T[T.day == day]; mids = set(T.mid.tolist())
    nd = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    fs = sorted(glob.glob(f'{S}/tr/{day}_*.parquet')) + [f for f in (f'{S}/tr/{nd}_00.parquet', f'{S}/tr/{nd}_01.parquet') if os.path.exists(f)]
    D = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    D = D[D.mid.isin(mids)]
    D = D.drop_duplicates(['mid', 'slot', 'isb', 'sol', 'tok', 'vsr', 'vtr'])
    D = D.merge(T[['mid', 'slot', 'ts']].rename(columns={'slot': 'c_slot', 'ts': 't0'}), on='mid')
    D['rel'] = D.slot - D.c_slot; D['rts'] = D.ets - D.t0.astype(np.int64)
    D = D[(D.rel >= 0) & (D.rts <= 130)]
    D['fee_t'] = np.where(D.fee >= 0, D.fee, 95) + np.where(D.cfee >= 0, D.cfee, 30)
    D['rms'] = D.recv // 1000
    D = D.sort_values(['mid', 'rel', 'rms', 'seq'])
    R = []
    for mid, g in D.groupby('mid', sort=False):
        g = exec_order(g)
        p = dict(rel=g.rel.to_numpy(np.int64), rts=g.rts.to_numpy(np.int64), vsr=g.vsr.to_numpy(np.float64),
                 vtr=g.vtr.to_numpy(np.float64), fee=g.fee_t.to_numpy(np.float64), isb=g.isb.to_numpy(),
                 sol=g.sol.to_numpy(np.float64), tok=g.tok.to_numpy(np.float64))
        r2, _ = sim_entry(p, 2); r3, s3 = sim_entry(p, 3)
        R.append((int(mid), len(g), r2, r3, s3, *miles(p)))
    R = pd.DataFrame(R, columns=['mid', 'ntr', 'ret2', 'ret3', 'secs3', 't5', 't20', 't50', 'peak'])
    R.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    return day, len(T), len(R)

if __name__ == '__main__':
    os.makedirs(f'{S}/sim', exist_ok=True)
    with Pool(int(os.environ.get('NP', 6))) as pool:
        for r in pool.imap_unordered(day_job, sys.argv[1:]): print(r, flush=True)
