"""Per-launch ret under each exit rule for ALL launches of one day (engine rules, = research/exits/sim.py sim_mint with
the engine fill 'end of the trigger slot'). Reuses exits/sim.py exec_order (engine exec_order port).
usage: sim2.py DAY [DAY ...]   (5-process pool, one day per task) -> scratch/exits2/sim/<day>.parquet"""
import glob, os, sys, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, '/root/aiden-bot/research/exits')
from sim import exec_order, INIT_VSR, INIT_VTR, HOLE, SIZE, TX
S = '/root/.hermes/cache/scratch/exits2'
RULES = {'BASE': (1.3, 0.8, 120), 'A': (2.0, 0.4, 120), 'B': (2.0, 0.4, 300), 'C': (1.5, 0.7, 300), 'D': (1.3, 0.8, 300)}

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
    out = {}
    for name, (tp, sl, tl) in RULES.items():
        cand = rt <= tl
        h = np.nonzero(cand & ((px >= tp) | (px <= sl)))[0]
        if len(h):
            k = nxt + h[0]; why = 0 if px[h[0]] >= tp else 1
            ks = send[k]; out[name] = (val(ks), why, float(np.clip(rts[ks], 0, tl)), vsr[ks] > 114e9)
        else:
            c = np.nonzero(cand)[0]; k = nxt + c[-1] if len(c) else None
            out[name] = (val(k), 2, float(tl), (vsr[k] > 114e9) if k is not None else False)
    return out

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
    D = D[(D.rel >= 0) & (D.rts <= 310)]
    D['fee_t'] = np.where(D.fee >= 0, D.fee, 95) + np.where(D.cfee >= 0, D.cfee, 30)
    D['rms'] = D.recv // 1000
    D = D.sort_values(['mid', 'rel', 'rms', 'seq'])
    rows = []
    for mid, g in D.groupby('mid', sort=False):
        g = exec_order(g)
        p = dict(rel=g.rel.to_numpy(np.int64), rts=g.rts.to_numpy(np.int64), vsr=g.vsr.to_numpy(np.float64),
                 vtr=g.vtr.to_numpy(np.float64), fee=g.fee_t.to_numpy(np.float64), isb=g.isb.to_numpy(),
                 sol=g.sol.to_numpy(np.float64), tok=g.tok.to_numpy(np.float64))
        o = sim_mint(p); r = dict(mid=int(mid), ntr=len(g))
        for k, (v, why, secs, grad) in o.items(): r.update({f'ret_{k}': v, f'why_{k}': why, f'secs_{k}': secs, f'grad_{k}': grad})
        rows.append(r)
    R = pd.DataFrame(rows); R.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    return day, len(T), len(R)

if __name__ == '__main__':
    os.makedirs(f'{S}/sim', exist_ok=True)
    with Pool(int(os.environ.get('NP', 5))) as pool:
        for r in pool.imap_unordered(day_job, sys.argv[1:]): print(r, flush=True)
