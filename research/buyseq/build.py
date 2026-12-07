"""BUYSEQ stage 1b: per-slot state features + 'if bought at slot k+1' labels, per launch day.
Input: cache/tr (xb.py relay TradeEvents with wallets), cache/targets.parquet, traps/cache/pit.parquet (point-in-time wallet
history of early buyers -> trap/known flags of a wallet at trade time, results known before that launch's t0 only).
Exec order / fill / hole rule / fees / ret = research/exits/sim.py + skidea/sim_l3.py (stored-ret rule):
  entry for decision k (end of slot k) = state after the last trade with rel slot <= k+1 (+ hole rule on the next trade),
  0.1 SOL priced on the curve (own impact), exit +30/-20 at the end of the trigger slot, time limit = create + 120 s + 0.4 s x (k-1)
  (k=1 -> slot-2 buy, limit create + 120 s = stored ret rule), sale of the position into the later curve state, fees as recorded,
  minus 2 x 0.0003 SOL.
Rows: launches with >= 2 trades by rel slot 25; k = 1..25 while the curve is not graduated (entry vsr <= 114 SOL) and not dead
(price <= 0.3 x max so far AND <= 0.5 x slot-1 price). Features at k use only trades with rel slot <= k.
-> cache/days/<day>.parquet (float32 features + label), cache/par/<day>.parquet (k=1 label of every launch with trades: parity)
usage: build.py DAY [DAY...]   (NP-process pool)"""
import glob, os, sys, struct, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, '/root/aiden-bot/research/exits')
from sim import exec_order, INIT_VSR, INIT_VTR, HOLE, SIZE, TX
S = '/root/aiden-bot/research/buyseq/cache'
K = 25; TP, SL = 0.30, 0.20
P0 = INIT_VSR / INIT_VTR
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
def w64(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return struct.unpack('<q', n.to_bytes(32, 'big')[:8])[0]

FEATS = ['k', 'secs', 'since_last', 'n_tr', 'n_buy', 'n_sell', 'buy_sol', 'sell_sol', 'nb_u', 'ns_u', 'ls_buy', 'ls_sell', 'ls_n',
         'nf1', 'nf3', 'nw1', 'nw3', 'nw_all', 'dev_buy', 'dev_sold', 'dev_sell_sol', 'dev_sold_sh', 'dev_sell_age',
         'n_early', 'early_sold_n', 'early_sold_sh', 'early_sold_sol', 'early_tok_sh',
         'trap_n', 'trap_buy', 'trap_sell', 'known_n', 'known_mret', 'b0_sh', 'b0_n', 'p_p1', 'pmax_p1', 'pmin_p1', 'p_pmax',
         'curve', 'maxbuy', 'maxsell', 'ls_maxbuy', 'top_sh', 'sell_sh', 'p_slope3']
LAB = ['ret', 'xsecs', 'pr2', 'why']

def entry_sim(p, E, lim, cache):
    rel, rts, vsr, vtr, fee = p['rel'], p['rts'], p['vsr'], p['vtr'], p['fee']
    n = len(rel); e = int(np.searchsorted(rel, E, 'right')) - 1
    key = (e, lim)
    if key in cache: return cache[key]
    if e >= 0: ev, et, ef = vsr[e], vtr[e], fee[e]
    else: ev, et, ef = float(INIT_VSR), float(INIT_VTR), 125.0
    nxt = e + 1
    if nxt < n:
        pv = vsr[nxt] - p['sol'][nxt] if p['isb'][nxt] == 1 else vsr[nxt] + p['sol'][nxt]
        pt = vtr[nxt] + p['tok'][nxt] if p['isb'][nxt] == 1 else vtr[nxt] - p['tok'][nxt]
        if pv > ev + HOLE: ev, et = pv, pt
    if ev > 114e9: cache[key] = (np.nan, np.nan, ev / et, 4); return cache[key]
    lam = SIZE * 1e9 / (1 + ef / 1e4); tokens = et - ev * et / (ev + lam)
    def val(i):
        if i is None: x, y, f = ev, et, ef
        else: x, y, f = vsr[i], vtr[i], fee[i]
        return ((x - x * y / (y + tokens)) * (1 - f / 1e4) / 1e9 - SIZE - 2 * TX) / SIZE
    px = (vsr[nxt:] / vtr[nxt:]) / (ev / et); rt = rts[nxt:]
    cand = rt <= lim
    w = np.nonzero(cand & ((px >= 1 + TP) | (px <= 1 - SL)))[0]
    if len(w):
        send = int(np.searchsorted(rel, rel[nxt + w[0]], 'right')) - 1
        r = (val(send), float(np.clip(rts[send], 0, lim)), ev / et, 0 if px[w[0]] >= 1 + TP else 1)
    else:
        c = np.nonzero(cand)[0]
        r = (val(nxt + c[-1]) if len(c) else val(None), float(lim), ev / et, 2)
    cache[key] = r
    return r

def feats(p, dev, early_rel=1):
    rel = p['rel']; n = len(rel); isb = p['isb'] == 1; sol = p['sol'] / 1e9; tok = p['tok']; u = p['user']
    ks = np.arange(1, K + 1); j = np.searchsorted(rel, ks, 'right') - 1          # last event idx with rel <= k
    def C(x): return np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    def at(Cx, kk):                                                               # cum value at end of slot kk (array)
        jj = np.searchsorted(rel, kk, 'right'); return Cx[jj]
    bs = np.where(isb, sol, 0.0); ss = np.where(~isb, sol, 0.0)
    Cb, Cs, Cnb, Cns = C(bs), C(ss), C(isb.astype(float)), C((~isb).astype(float))
    F = {}
    F['k'] = ks.astype(float)
    F['secs'] = np.where(j >= 0, p['rts'][np.maximum(j, 0)], 0).astype(float)
    F['since_last'] = np.where(j >= 0, ks - rel[np.maximum(j, 0)], ks).astype(float)
    F['n_tr'] = (j + 1).astype(float); F['n_buy'] = Cnb[j + 1]; F['n_sell'] = Cns[j + 1]
    F['buy_sol'] = Cb[j + 1]; F['sell_sol'] = Cs[j + 1]
    _, fb = np.unique(np.where(isb, u, np.iinfo(np.int64).min), return_index=True); fbm = np.zeros(n); fbm[fb] = 1; fbm[~isb] = 0
    _, fs = np.unique(np.where(~isb, u, np.iinfo(np.int64).min), return_index=True); fsm = np.zeros(n); fsm[fs] = 1; fsm[isb] = 0
    _, fa = np.unique(u, return_index=True); fam = np.zeros(n); fam[fa] = 1
    F['nb_u'] = C(fbm)[j + 1]; F['ns_u'] = C(fsm)[j + 1]
    F['ls_buy'] = Cb[j + 1] - at(Cb, ks - 1); F['ls_sell'] = Cs[j + 1] - at(Cs, ks - 1)
    F['ls_n'] = (j + 1) - np.searchsorted(rel, ks - 1, 'right')
    F['nf1'] = F['ls_buy'] - F['ls_sell']
    F['nf3'] = (Cb[j + 1] - at(Cb, ks - 3)) - (Cs[j + 1] - at(Cs, ks - 3))
    Cfa = C(fam); F['nw1'] = Cfa[j + 1] - at(Cfa, ks - 1); F['nw3'] = Cfa[j + 1] - at(Cfa, ks - 3); F['nw_all'] = Cfa[j + 1]
    dv = np.isin(u, dev)
    Cdb = C(np.where(dv & isb, sol, 0)); Cds = C(np.where(dv & ~isb, sol, 0))
    Cdtb = C(np.where(dv & isb, tok, 0)); Cdts = C(np.where(dv & ~isb, tok, 0))
    F['dev_buy'] = Cdb[j + 1]; F['dev_sell_sol'] = Cds[j + 1]; F['dev_sold'] = (C((dv & ~isb).astype(float))[j + 1] > 0).astype(float)
    F['dev_sold_sh'] = Cdts[j + 1] / np.maximum(Cdtb[j + 1], 1.0)
    fdev = np.nonzero(dv & ~isb)[0]
    if len(fdev): F['dev_sell_age'] = np.where(j >= fdev[0], ks - rel[fdev[0]], -1).astype(float)
    else: F['dev_sell_age'] = np.full(K, -1.0)
    em = isb & (rel <= early_rel) & ~dv; eset = np.unique(u[em]); ie = np.isin(u, eset) & ~dv
    F['n_early'] = np.full(K, float(len(eset)))
    esell = ie & ~isb
    _, fe = np.unique(np.where(esell, u, np.iinfo(np.int64).min), return_index=True); fem = np.zeros(n); fem[fe] = 1; fem[~esell] = 0
    F['early_sold_n'] = C(fem)[j + 1]; F['early_sold_sh'] = F['early_sold_n'] / max(len(eset), 1)
    F['early_sold_sol'] = C(np.where(esell, sol, 0))[j + 1]
    etb = np.where(em, tok, 0).sum(); F['early_tok_sh'] = C(np.where(esell, tok, 0))[j + 1] / max(etb, 1.0)
    tr = p['trap']; kn = p['known']; mr = p['mret']
    tb = isb & tr
    _, ft = np.unique(np.where(tb, u, np.iinfo(np.int64).min), return_index=True); ftm = np.zeros(n); ftm[ft] = 1; ftm[~tb] = 0
    F['trap_n'] = C(ftm)[j + 1]; F['trap_buy'] = C(np.where(tb, sol, 0))[j + 1]; F['trap_sell'] = C(np.where(~isb & tr, sol, 0))[j + 1]
    kb = isb & kn
    _, fk = np.unique(np.where(kb, u, np.iinfo(np.int64).min), return_index=True); fkm = np.zeros(n); fkm[fk] = 1; fkm[~kb] = 0
    F['known_n'] = C(fkm)[j + 1]
    ws = C(np.where(kb, sol, 0))[j + 1]; wr = C(np.where(kb, sol * np.nan_to_num(mr), 0))[j + 1]
    F['known_mret'] = np.where(ws > 0, wr / np.maximum(ws, 1e-12), np.nan)
    b0 = C(np.where(isb & (rel == 0), sol, 0))[j + 1]; F['b0_sh'] = b0 / np.maximum(F['buy_sol'], 1e-9)
    F['b0_n'] = np.full(K, float(len(np.unique(u[isb & (rel == 0)]))))
    px = p['vsr'] / p['vtr']; pxa = np.concatenate([[P0], px]); pm = np.maximum.accumulate(pxa); pn = np.minimum.accumulate(pxa)
    j1 = j[0]; p1 = pxa[j1 + 1]; pk = pxa[j + 1]
    F['p_p1'] = pk / p1; F['pmax_p1'] = pm[j + 1] / p1; F['pmin_p1'] = pn[j + 1] / p1; F['p_pmax'] = pk / pm[j + 1]
    F['p_slope3'] = pk / pxa[np.searchsorted(rel, ks - 3, 'right')]
    F['curve'] = np.where(j >= 0, p['vsr'][np.maximum(j, 0)] / 1e9 - 30, 0.0)
    mb = np.maximum.accumulate(np.concatenate([[0.0], bs])); ms = np.maximum.accumulate(np.concatenate([[0.0], ss]))
    F['maxbuy'] = mb[j + 1]; F['maxsell'] = ms[j + 1]
    lsm = np.zeros(K)
    for i, kk in enumerate(ks):
        a = np.searchsorted(rel, kk - 1, 'right'); b = j[i] + 1
        if b > a: lsm[i] = bs[a:b].max()
    F['ls_maxbuy'] = lsm
    cum = {}; top = 0.0; topa = np.zeros(n + 1)
    for i in range(n):
        if isb[i]:
            c = cum.get(u[i], 0.0) + sol[i]; cum[u[i]] = c
            if c > top: top = c
        topa[i + 1] = top
    F['top_sh'] = topa[j + 1] / np.maximum(F['buy_sol'], 1e-9)
    F['sell_sh'] = F['sell_sol'] / np.maximum(F['buy_sol'], 1e-9)
    return F, j, p1, pk, pm[j + 1]

def mint_rows(mid, p, dev):
    cache = {}
    r1 = entry_sim(p, 2, 120.0, cache)
    rel = p['rel']
    if np.searchsorted(rel, K, 'right') < 2: return r1, None
    F, j, p1, pk, pmax = feats(p, dev)
    labs = []
    for k in range(1, K + 1):
        labs.append(entry_sim(p, k + 1, 120.0 + 0.4 * (k - 1), cache))
    L = np.array(labs, dtype=np.float64)
    p2 = r1[2]
    keep = np.isfinite(L[:, 0]) & ~((pk <= 0.3 * pmax) & (pk <= 0.5 * p1))
    if not keep.any(): return r1, None
    M = np.column_stack([F[f] for f in FEATS] + [L[:, 0], L[:, 1], L[:, 2] / p2, L[:, 3]])[keep]
    return r1, (np.full(keep.sum(), mid, np.int32), M.astype(np.float32))

def mint_work(items):
    par, mids, Ms = [], [], []
    for mid, p, dev in items:
        g = exec_order(p)
        q = dict(rel=g.rel.to_numpy(np.int64), rts=g.rts.to_numpy(np.int64), vsr=g.vsr.to_numpy(np.float64),
                 vtr=g.vtr.to_numpy(np.float64), fee=g.fee_t.to_numpy(np.float64), isb=g.isb.to_numpy(),
                 sol=g.sol.to_numpy(np.float64), tok=g.tok.to_numpy(np.float64), user=g.user.to_numpy(np.int64),
                 trap=g.trap.to_numpy(bool), known=g.known.to_numpy(bool), mret=g.mret.to_numpy(np.float64))
        r1, out = mint_rows(mid, q, dev)
        par.append((mid, len(g)) + tuple(r1))
        if out is not None: mids.append(out[0]); Ms.append(out[1])
    return par, mids, Ms

PIT = None
def load_pit():
    P = pd.read_parquet('/root/aiden-bot/research/traps/cache/pit.parquet', columns=['wallet', 't0', 'n_past', 'm_ret'])
    wu = P.wallet.unique(); m = {w: w64(w) for w in wu}
    P['u'] = P.wallet.map(m).astype(np.int64)
    return P[['u', 't0', 'n_past', 'm_ret']].sort_values('t0').reset_index(drop=True)

def day_job(day):
    out = f'{S}/days/{day}.parquet'
    if os.path.exists(out): return day, 'skip'
    T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'slot', 't0', 'day', 'signer', 'creator'])
    T = T[T.day == day]; mids = set(T.mid.tolist())
    nd = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    fs = sorted(glob.glob(f'{S}/tr/{day}_*.parquet')) + [f for f in (f'{S}/tr/{nd}_00.parquet',) if os.path.exists(f)]
    D = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    D = D[D.mid.isin(mids)]
    D = D.drop_duplicates(['mid', 'slot', 'isb', 'sol', 'tok', 'vsr', 'vtr'])
    D = D.merge(T[['mid', 'slot', 't0']].rename(columns={'slot': 'c_slot'}), on='mid')
    D['rel'] = D.slot - D.c_slot; D['rts'] = D.ets - D.t0.astype(np.int64)
    D = D[(D.rel >= 0) & (D.rts <= 145)]
    D['fee_t'] = np.where(D.fee >= 0, D.fee, 95) + np.where(D.cfee >= 0, D.cfee, 30)
    D['rms'] = D.recv // 1000
    # point-in-time wallet history: latest pit row of this wallet with launch t0 < trade time
    D = D.sort_values('ets', kind='stable')
    D = pd.merge_asof(D, PIT, left_on='ets', right_on='t0', left_by='user', right_by='u', allow_exact_matches=False,
                      suffixes=('', '_p'))
    D['known'] = D.n_past.fillna(0) >= 5; D['trap'] = (D.n_past.fillna(0) >= 10) & (D.m_ret.fillna(0) <= -0.4)
    D['mret'] = np.where(D.known, D.m_ret, np.nan)
    D = D.sort_values(['mid', 'rel', 'rms', 'seq'])
    dev = {int(m): np.array([w64(s), w64(c)], np.int64) for m, s, c in zip(T.mid, T.signer, T.creator)}
    items = [(int(m), g, dev[int(m)]) for m, g in D.groupby('mid', sort=False)]
    par, mids_, Ms = mint_work(items)
    Pq = pd.DataFrame(par, columns=['mid', 'ntr', 'ret1', 'xsecs1', 'pe2', 'why1'])
    os.makedirs(f'{S}/par', exist_ok=True); Pq.to_parquet(f'{S}/par/{day}.parquet')
    M = np.concatenate(Ms) if Ms else np.zeros((0, len(FEATS) + 4), np.float32)
    R = pd.DataFrame(M, columns=FEATS + LAB); R.insert(0, 'mid', np.concatenate(mids_) if mids_ else np.zeros(0, np.int32))
    R.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    return day, len(T), len(Pq), R.mid.nunique(), len(R)

def init():
    global PIT
    PIT = load_pit()

if __name__ == '__main__':
    os.makedirs(f'{S}/days', exist_ok=True)
    with Pool(int(os.environ.get('NP', 2)), initializer=init) as pool:
        for r in pool.imap_unordered(day_job, sys.argv[1:]): print(r, flush=True)
