"""Backtest of the fast-adapting rug vetoes on the LIVE rule (SIMULATED), 20 Nov -> 2 Dec 12:00 UTC.
Live rule: F1 top 2% (q98 of yesterday), tiers 0.0425 x [0.5,1,1,1,2] by margin, +30/-20/120 s, max 5 open; 'purple' = 2nd flat 0.0425
buy when fp agrees (fp walk-forward >= its q98 cut), 2nd-leg curve impact as stackfp/eval.py. Veto = skip BOTH legs if P >= thr.
Detector P per coin from hourly.py (cache/hr/*), same seed as F1/fp. Rules with and without purple.
env SEEDS=1,2,3,4 TAG
-> runs_<TAG>.csv, curves_<TAG>.parquet
"""
import os, sys, glob, re, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/stackfp')
from eval import cap_keep, dd, impact, MULT, LIVE, BASE
R = '/root/aiden-bot/research/fastrug'; C = f'{R}/cache'
RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'; SF = '/root/aiden-bot/research/stackfp/cache/scores'
F2 = '/root/aiden-bot/research/fac2/cache/scores'
E1 = 1796169600
PER = {'26Nov-2Dec12h': ('2026-11-26', '2026-12-02'), '26Nov-1Dec': ('2026-11-26', '2026-12-01'),
       '29Nov-1Dec': ('2026-11-29', '2026-12-01'), '2Dec 00-12h': ('2026-12-02', '2026-12-02')}
NDAYS = lambda a, b: sum(a <= d <= b for d in DAYS) - (0.5 if b >= '2026-12-02' else 0)
DAYS = pd.date_range('2026-11-26', '2026-12-02').strftime('%Y-%m-%d').tolist()
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1,2').split(',')]
TAG = os.environ.get('TAG', 'final')
THR = [0.2, 0.3]
M = pd.read_parquet(f'{C}/meta.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs', 's_rsr_sol']).set_index('mint')
LAB = pd.read_parquet(f'{C}/cache_m/labels.parquet', columns=['mint', 'fac_old', 'v2']).drop_duplicates('mint').set_index('mint')

def cat(pref, seed):
    fl = []
    for d in DAYS:
        if pref == 'F1': f = f'{RW}/F1_s{seed}_{d}.parquet' if d <= '2026-11-25' else f'{E3}/STORED_s{seed}_{d}.parquet' if d <= '2026-11-29' else f'{F2}/F1_s{seed}_{d}.parquet' if d <= '2026-12-01' else f'{C}/scores/F1_s{seed}_{d}.parquet'
        else: f = f'{SF}/base_s{seed}_{d}.parquet' if d <= '2026-11-29' else f'{F2}/base_s{seed}_{d}.parquet' if d <= '2026-12-01' else f'{C}/scores/base_s{seed}_{d}.parquet'
        fl.append(pd.read_parquet(f))
    return pd.concat(fl, ignore_index=True).drop_duplicates('mint').set_index('mint')

def variants(seed):
    out = {}
    want = os.environ.get('VARS', 'OLD_N_none,OLD_H_none,GEN_H_hl24').split(',')
    for nm in want:
        fl = sorted(glob.glob(f'{C}/hr/{nm}_s{seed}_*.parquet'))
        if not fl: continue
        out[nm] = pd.concat([pd.read_parquet(f, columns=['mint', 'p']) for f in fl]).drop_duplicates('mint').set_index('mint').p
    return out

def seed_data(seed):
    F = cat('F1', seed); B = cat('base', seed)
    Y = F[F.s >= F.cut].copy()
    Y = Y.join(M[['ts', 'ret', 'secs', 's_rsr_sol']], how='left'); Y = Y[np.isfinite(Y.ret)]
    Y['m1'] = Y.s - Y.cut
    b = B.reindex(Y.index); Y['fp'] = (b.s >= b.cut).to_numpy()
    V = variants(seed)
    for v, P in V.items(): Y['p_' + v] = np.nan_to_num(P.reindex(Y.index).to_numpy(), nan=0.0)
    Y['fac'] = (LAB.fac_old.reindex(Y.index) == 1).to_numpy(); Y['v2'] = (LAB.v2.reindex(Y.index) == 1).to_numpy()
    Y['secs'] = Y.secs.fillna(120)
    Y['size1'] = BASE * MULT[np.searchsorted(LIVE, Y.m1.to_numpy(), 'left')]
    return Y.reset_index().sort_values('ts').reset_index(drop=True), list(V)

def legs(Y, veto, second=True):
    K = Y[~veto]
    A = pd.DataFrame({'mint': K.mint, 'day': K.day, 'ts': K.ts, 'secs': K.secs, 'ret': K.ret, 'size': K.size1, 'leg': 1})
    out = [A]
    if second:
        Q = K[K.fp.to_numpy()]
        V = 30.0 + Q.s_rsr_sol.fillna(0).to_numpy()
        g2, _, _ = impact(Q.ret.to_numpy() + 0.006, V, Q.size1.to_numpy(), np.full(len(Q), BASE))
        out.append(pd.DataFrame({'mint': Q.mint, 'day': Q.day, 'ts': Q.ts + 1e-3, 'secs': Q.secs, 'ret': g2 - 0.006, 'size': BASE, 'leg': 2}))
    L = pd.concat(out).sort_values(['ts', 'leg'], kind='stable').reset_index(drop=True)
    L['sol'] = L['size'] * (L.ret + 0.006) - 0.0006
    keep = cap_keep(L.ts.to_numpy(), L.secs.to_numpy(), L.mint.to_numpy())
    return L[keep]

if __name__ == '__main__':
    rows, curves = [], {}
    for seed in SEEDS:
        Y, VN = seed_data(seed)
        rules = {'OFF': np.zeros(len(Y), bool)}
        for v in VN:
            for t in THR: rules[f'{v} {t:.1f}'] = Y['p_' + v].to_numpy() >= t
        for purple in ((True, False) if os.environ.get('NOPURPLE') else (True,)):
            for rn, veto in rules.items():
                Lk = legs(Y, veto, second=purple)
                if purple: curves[(rn, seed)] = Lk[['ts', 'day', 'sol']].reset_index(drop=True)
                for per, (a, b) in PER.items():
                    nd = NDAYS(a, b)
                    Kp = Lk[(Lk.day >= a) & (Lk.day <= b)]
                    pm = ((Y.day >= a) & (Y.day <= b)).to_numpy(); Yp = Y[pm]; sk = Yp[veto[pm]]
                    rows.append(dict(rule=rn, purple=purple, seed=seed, per=per, sol=Kp.sol.sum() / nd, dd=dd(Kp.sol.to_numpy()),
                                     n=len(Kp) / nd, rug=(Kp.ret < -.4).mean() * 100, skip=100 * len(sk) / max(1, len(Yp)),
                                     sk_rug=(sk.ret < -.4).sum() / nd, sk_win=(sk.ret > 0.2).sum() / nd, picks_rug=(Yp.ret < -.4).sum() / nd))
        print('seed', seed, 'done', len(VN), 'variants', flush=True)
    G = pd.DataFrame(rows); G.to_csv(f'{R}/runs_{TAG}.csv', index=False)
    pd.concat([c.assign(rule=k[0], seed=k[1]) for k, c in curves.items()]).to_parquet(f'{R}/curves_{TAG}.parquet')
    print('wrote', TAG)
