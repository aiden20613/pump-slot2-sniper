"""Delayed-entry backtest on the LIVE rule (SIMULATED). Picks = V0 (old F1 walk-forward) / V1F, seeds, s >= yesterday's q98
cut at end of slot 1 (unchanged). Tiers 0.0425 x [0.5,1,1,1,2] by slot-1 margin, PURPLE 2nd flat 0.0425 leg when fp also picks
(also delayed, priced after leg 1: stackfp impact() with V = curve SOL at the new entry), P&L per leg size*(ret+0.006)-0.0006,
max 5 open by real times (leg held from create+T to its exit). Variants: STORED (= f1fix eval, stored ret), T0 (own sim, slot 2),
T<sec>_<gate>_<tl>: gate g1/g2/g3 (see dsim.py), tl n = entry+120 s, c = create+120 s. Picks failing the gate are skipped.
env SEEDS=1 VARS=V0,V1F TAG -> runs_<TAG>.csv, daily_<TAG>.csv, legs_<TAG>.parquet"""
import os, sys, importlib.util, numpy as np, pandas as pd
os.environ.setdefault('PERS', 'TUNE,TEST,NEW,D2')
spec = importlib.util.spec_from_file_location('f1e', '/root/aiden-bot/research/f1fix/eval.py')
f1e = importlib.util.module_from_spec(spec); spec.loader.exec_module(f1e)
from importlib import import_module
cap_keep, dd, impact, MULT, LIVE, BASE = f1e.cap_keep, f1e.dd, f1e.impact, f1e.MULT, f1e.LIVE, f1e.BASE
R = '/root/aiden-bot/research/delay'; C = f'{R}/cache'
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]
VARS = os.environ.get('VARS', 'V0,V1F').split(',')
TAG = os.environ.get('TAG', 's1')
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'),
       'D2': ('2026-12-02', '2026-12-02'), 'NEW+D2': ('2026-11-26', '2026-12-02')}
TG = pd.read_parquet(f'{C}/targets.parquet').set_index('mid').mint
SIM = pd.read_parquet(f'{C}/sim.parquet'); SIM['mint'] = TG.reindex(SIM.mid).to_numpy()
VARIANTS = ['STORED', 'T0'] + [f'T{T}_{g}_{tl}' for T in (5, 10, 15, 20, 30, 45) for g in ('g1', 'g2', 'g3') for tl in ('n', 'c')]
SV = {}
for (T, tl), g in SIM.groupby(['T', 'tl']): SV[(int(T), tl)] = g.drop_duplicates('mint').set_index('mint')

def picks(v, seed, B):
    F = f1e.scores(v, seed)
    Y = F[F.s >= F.cut].copy()
    Y = Y.join(f1e.M[['ts', 'ret', 'secs', 's_rsr_sol']], how='inner'); Y = Y[np.isfinite(Y.ret)]
    Y['m1'] = Y.s - Y.cut
    b = B.reindex(Y.index); Y['fp'] = (b.s >= b.cut).to_numpy()
    Y['secs'] = Y.secs.fillna(120)
    Y['size1'] = BASE * MULT[np.searchsorted(LIVE, Y.m1.to_numpy(), 'left')]
    return Y

def legs(Y, var):
    Y = Y.copy()
    if var == 'STORED':
        Y['V'] = 30.0 + Y.s_rsr_sol.fillna(0); Y['why'] = np.where(Y.ret >= 0.25, 0, np.where(Y.ret < -0.15, 1, 2))
        Y['t_in'] = Y.ts; Y['ok'] = True
    else:
        if var == 'T0': T, g, tl = 0, 'g3', 'n'
        else: a, g, tl = var.split('_'); T = int(a[1:])
        S = SV[(T, tl)].reindex(Y.index)
        Y['ret'] = S.ret.to_numpy(); Y['secs'] = S.hold.to_numpy(); Y['why'] = S.why.to_numpy(); Y['V'] = S.V.to_numpy()
        ok = np.isfinite(Y.ret.to_numpy())
        if g != 'g3': ok &= S[g].fillna(False).to_numpy().astype(bool)
        Y['ok'] = ok; Y['t_in'] = Y.ts + (T - 0.5 if T else 0)
    Y = Y[Y.ok].reset_index().sort_values('t_in').reset_index(drop=True)
    A = pd.DataFrame({'mint': Y.mint, 'day': Y.day, 'ts': Y.t_in, 'secs': Y.secs, 'ret': Y.ret, 'size': Y.size1, 'leg': 1, 'why': Y.why})
    Q = Y[Y.fp.to_numpy()]
    g2, _, _ = impact(Q.ret.to_numpy() + 0.006, Q.V.to_numpy(), Q.size1.to_numpy(), np.full(len(Q), BASE))
    L = pd.concat([A, pd.DataFrame({'mint': Q.mint, 'day': Q.day, 'ts': Q.t_in + 1e-3, 'secs': Q.secs, 'ret': g2 - 0.006,
                                    'size': BASE, 'leg': 2, 'why': Q.why})]).sort_values(['ts', 'leg'], kind='stable').reset_index(drop=True)
    L['sol'] = L['size'] * (L.ret + 0.006) - 0.0006
    L = L[cap_keep(L.ts.to_numpy(), L.secs.to_numpy(), L.mint.to_numpy())].reset_index(drop=True)
    L['rug'] = L.ret < -0.4
    return L

if __name__ == '__main__':
    rows, daily, out = [], [], []
    for seed in SEEDS:
        B = pd.concat([pd.read_parquet(f1e.stored('base', seed, d)) for d in f1e.DAYS], ignore_index=True).drop_duplicates('mint').set_index('mint')
        for v in VARS:
            Y = picks(v, seed, B); npk = len(Y); miss = (~Y.index.isin(SV[(0, 'n')].index)).sum()
            print(v, seed, 'picks', npk, 'no path', miss, flush=True)
            for var in VARIANTS:
                L = legs(Y, var); out.append(L.assign(model=v, seed=seed, var=var))
                for per, (a, b) in PER.items():
                    nd = f1e.ndays(a, b); K = L[(L.day >= a) & (L.day <= b)]; K1 = K[K.leg == 1]
                    rows.append(dict(model=v, seed=seed, var=var, per=per, sol_day=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()),
                                     buys_day=len(K1) / nd, rug=100 * K1.rug.mean(), tp=100 * (K1.why == 0).mean(),
                                     mSOL_buy=1000 * K.sol.sum() / max(len(K1), 1), pct=100 * K.sol.sum() / K['size'].sum()))
                for d, K in L[L.day >= '2026-11-26'].groupby('day'):
                    K1 = K[K.leg == 1]
                    daily.append(dict(model=v, seed=seed, var=var, day=d, sol=K.sol.sum(), dd=dd(K.sol.to_numpy()), buys=len(K1),
                                      rug=100 * K1.rug.mean(), tp=100 * (K1.why == 0).mean()))
    G = pd.DataFrame(rows); G.to_csv(f'{R}/runs_{TAG}.csv', index=False)
    pd.DataFrame(daily).to_csv(f'{R}/daily_{TAG}.csv', index=False)
    pd.concat(out).to_parquet(f'{R}/legs_{TAG}.parquet')
    print('done', len(G))
