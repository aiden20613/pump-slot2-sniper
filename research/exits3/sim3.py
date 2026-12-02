"""Per-launch result under 60 TIGHT exits (TP +15/+20/+25/+30/+40 x SL -10/-15/-20/-30 x hold 30/60/120 s) for ALL launches
of one day. Same engine rules as research/exits2/sim2.py (= exits/sim.py sim_mint, fill = end of the trigger slot):
entry = last trade with rel slot <= 2 (+ hole rule), trigger = first trade with rts <= hold whose spot price / entry >= TP or
<= SL, sale at the end of that slot; no trigger -> last trade with rts <= hold. ret = sale of a 0.1 SOL position, fees as
recorded, minus 2 x 0.0003 SOL. Rule code: t<TP>s<SL>h<hold>, e.g. t30s20h120 = +30/-20/120 s (live).
usage: sim3.py DAY [DAY ...]   (NP-process pool) -> cache/sim/<day>.parquet
"""
import glob, os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, '/root/aiden-bot/research/exits')
from sim import exec_order, INIT_VSR, INIT_VTR, HOLE, SIZE, TX
S = '/root/aiden-bot/research/exits3/cache'
TPS = (15, 20, 25, 30, 40); SLS = (10, 15, 20, 30); HOLDS = (30, 60, 120)
RULES = [(tp, sl, h) for h in HOLDS for tp in TPS for sl in SLS]
def code(tp, sl, h): return f't{tp}s{sl}h{h}'
CODES = [code(*r) for r in RULES]

def sim_mint(p):
    rel, rts, vsr, vtr, fee = p['rel'], p['rts'], p['vsr'], p['vtr'], p['fee']
    n = len(rel); last2 = np.nonzero(rel <= 2)[0]
    if len(last2): e = last2[-1]; ev, et, ef = vsr[e], vtr[e], fee[e]; nxt = e + 1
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
    send = np.searchsorted(rel, rel, 'right') - 1
    BIG = 1 << 60
    out = []
    for h in HOLDS:
        cand = rt <= h
        c = np.nonzero(cand)[0]
        if len(c): kl = nxt + c[-1]; vl = val(kl); gl = vsr[kl] > 114e9
        else: vl = val(None); gl = False
        ftp = {}
        for tp in TPS:
            w = np.nonzero(cand & (px >= 1 + tp / 100))[0]; ftp[tp] = w[0] if len(w) else BIG
        fsl = {}
        for sl in SLS:
            w = np.nonzero(cand & (px <= 1 - sl / 100))[0]; fsl[sl] = w[0] if len(w) else BIG
        for tp in TPS:
            for sl in SLS:
                a, b = ftp[tp], fsl[sl]
                if a == BIG and b == BIG: out.append((vl, 2, float(h), gl)); continue
                j = min(a, b); why = 0 if a < b else 1
                ks = send[nxt + j]
                out.append((val(ks), why, float(np.clip(rts[ks], 0, h)), vsr[ks] > 114e9))
    return out   # order: for h, for tp, for sl  == RULES order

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
    mids_o = []; ntr = []; RET = []; WHY = []; SECS = []; GRAD = []
    for mid, g in D.groupby('mid', sort=False):
        g = exec_order(g)
        p = dict(rel=g.rel.to_numpy(np.int64), rts=g.rts.to_numpy(np.int64), vsr=g.vsr.to_numpy(np.float64),
                 vtr=g.vtr.to_numpy(np.float64), fee=g.fee_t.to_numpy(np.float64), isb=g.isb.to_numpy(),
                 sol=g.sol.to_numpy(np.float64), tok=g.tok.to_numpy(np.float64))
        o = sim_mint(p); mids_o.append(int(mid)); ntr.append(len(g))
        RET.append([x[0] for x in o]); WHY.append([x[1] for x in o]); SECS.append([x[2] for x in o]); GRAD.append([x[3] for x in o])
    R = {'mid': np.array(mids_o, np.int32), 'ntr': np.array(ntr, np.int32)}
    RET = np.array(RET, np.float64).reshape(-1, len(CODES)); WHY = np.array(WHY, np.int8).reshape(-1, len(CODES))
    SECS = np.array(SECS, np.float32).reshape(-1, len(CODES)); GRAD = np.array(GRAD, bool).reshape(-1, len(CODES))
    for j, c in enumerate(CODES):
        R[f'ret_{c}'] = RET[:, j]; R[f'why_{c}'] = WHY[:, j]; R[f'secs_{c}'] = SECS[:, j]; R[f'grad_{c}'] = GRAD[:, j]
    R = pd.DataFrame(R); R.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    return day, len(T), len(R)

if __name__ == '__main__':
    os.makedirs(f'{S}/sim', exist_ok=True)
    with Pool(int(os.environ.get('NP', 5))) as pool:
        for r in pool.imap_unordered(day_job, sys.argv[1:]): print(r, flush=True)
