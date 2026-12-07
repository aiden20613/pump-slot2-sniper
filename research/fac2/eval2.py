"""Backtest of the factory veto on the LIVE rule 'purple' (stackfp R2aF): F1 top 2% with tiers 0.0425 x [0.5,1,1,1,2] by margin,
+ a 2nd flat 0.0425 buy when fp agrees (fp 'base' walk-forward >= its q98 cut), 2nd-leg curve impact as stackfp/eval.py,
max 5 open (each leg one slot), +30/-20/120 s stored ret, P&L per leg size*(ret+0.006)-0.0006. SIMULATED.
Veto = skip BOTH legs of a coin with detector P >= thr. Detector variants OLD / N1 / N2 (det2.py), same seed as F1/fp.
env SEEDS=1,2,3,4 TAG
-> runs_<TAG>.csv, daily_<TAG>.csv, curves_<TAG>.parquet
"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/stackfp')
from eval import cap_keep, dd, impact, MULT, LIVE, BASE
R = '/root/aiden-bot/research/fac2'; C = f'{R}/cache'
RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'; SF = '/root/aiden-bot/research/stackfp/cache/scores'
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'), 'NEW2': ('2026-11-29', '2026-12-01')}
DAYS = pd.date_range('2026-10-30', '2026-12-01').strftime('%Y-%m-%d').tolist()
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1,2,3,4').split(',')]
TAG = os.environ.get('TAG', 'final')
VARS = [v for v in os.environ.get('VARS', 'OLD,N1,N2').split(',')]
THR = [0.2, 0.3, 0.4, 0.5]
M = pd.read_parquet(f'{C}/meta.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs', 's_rsr_sol']).set_index('mint')
LAB = pd.read_parquet(f'{R}/cache_m/labels.parquet', columns=['mint', 'fac_old', 'v2']).drop_duplicates('mint').set_index('mint')

def cat(pref, seed):
    fl = []
    for d in DAYS:
        if pref == 'F1': f = f'{RW}/F1_s{seed}_{d}.parquet' if d <= '2026-11-25' else f'{E3}/STORED_s{seed}_{d}.parquet' if d <= '2026-11-29' else f'{C}/scores/F1_s{seed}_{d}.parquet'
        else: f = f'{SF}/base_s{seed}_{d}.parquet' if d <= '2026-11-29' else f'{C}/scores/base_s{seed}_{d}.parquet'
        fl.append(pd.read_parquet(f))
    return pd.concat(fl, ignore_index=True).drop_duplicates('mint').set_index('mint')

def seed_data(seed):
    F = cat('F1', seed); B = cat('base', seed)
    Y = F[F.s >= F.cut].copy()
    Y = Y.join(M[['ts', 'ret', 'secs', 's_rsr_sol']], how='left'); Y = Y[np.isfinite(Y.ret)]
    Y['m1'] = Y.s - Y.cut
    b = B.reindex(Y.index); Y['fp'] = (b.s >= b.cut).to_numpy()
    for v in VARS:
        P = pd.read_parquet(f'{C}/det/{v}_s{seed}.parquet').drop_duplicates('mint').set_index('mint').p
        Y['p_' + v] = np.nan_to_num(P.reindex(Y.index).to_numpy(), nan=0.0)
    Y['fac'] = (LAB.fac_old.reindex(Y.index) == 1).to_numpy(); Y['v2'] = (LAB.v2.reindex(Y.index) == 1).to_numpy()
    Y['secs'] = Y.secs.fillna(120)
    Y['size1'] = BASE * MULT[np.searchsorted(LIVE, Y.m1.to_numpy(), 'left')]
    return Y.reset_index().sort_values('ts').reset_index(drop=True)

def legs(Y, veto, second=True):
    K = Y[~veto]
    A = pd.DataFrame({'mint': K.mint, 'day': K.day, 'ts': K.ts, 'secs': K.secs, 'ret': K.ret, 'size': K.size1, 'leg': 1, 'fac': K.fac, 'v2': K.v2})
    out = [A]
    if second:
        Q = K[K.fp.to_numpy()]
        V = 30.0 + Q.s_rsr_sol.fillna(0).to_numpy()
        g2, _, _ = impact(Q.ret.to_numpy() + 0.006, V, Q.size1.to_numpy(), np.full(len(Q), BASE))
        out.append(pd.DataFrame({'mint': Q.mint, 'day': Q.day, 'ts': Q.ts + 1e-3, 'secs': Q.secs, 'ret': g2 - 0.006, 'size': BASE, 'leg': 2, 'fac': Q.fac, 'v2': Q.v2}))
    L = pd.concat(out).sort_values(['ts', 'leg'], kind='stable').reset_index(drop=True)
    L['sol'] = L['size'] * (L.ret + 0.006) - 0.0006
    keep = cap_keep(L.ts.to_numpy(), L.secs.to_numpy(), L.mint.to_numpy())
    return L[keep]

if __name__ == '__main__':
    rows, daily, curves = [], [], {}
    for seed in SEEDS:
        Y = seed_data(seed)
        rules = {'OFF (purple, no veto)': np.zeros(len(Y), bool)}
        for v in VARS:
            for t in THR: rules[f'{v} {t:.1f}'] = Y['p_' + v].to_numpy() >= t
        rules['F1 alone, no veto'] = None
        for rn, veto in rules.items():
            Lk = legs(Y, np.zeros(len(Y), bool), second=False) if veto is None else legs(Y, veto)
            dser = Lk.groupby('day').sol.sum().reindex(DAYS).fillna(0); daily.append(dser.rename(f'{rn}|{seed}'))
            curves[(rn, seed)] = Lk[['ts', 'day', 'sol']].reset_index(drop=True)
            for per, (a, b) in PER.items():
                nd = sum(a <= d <= b for d in DAYS)
                Kp = Lk[(Lk.day >= a) & (Lk.day <= b)]
                Yp = Y[(Y.day >= a) & (Y.day <= b)]; vp = (veto if veto is not None else np.zeros(len(Y), bool))[((Y.day >= a) & (Y.day <= b)).to_numpy()]
                sk = Yp[vp]
                rows.append(dict(rule=rn, seed=seed, per=per, sol=Kp.sol.sum() / nd, dd=dd(Kp.sol.to_numpy()), worst=dser.loc[a:b].min(),
                                 n=len(Kp) / nd, n2=(Kp.leg == 2).sum() / nd, rug=(Kp.ret < -.4).mean(), facb=Kp.fac.mean(), v2b=Kp.v2.mean(),
                                 skipped=len(sk) / nd, sk_rug=(sk.ret < -.4).mean() if len(sk) else np.nan, sk_mach=(sk.fac | sk.v2).mean() if len(sk) else np.nan,
                                 sk_v2=sk.v2.sum() / nd, sk_win=(sk.ret > 0.2).sum() / nd, sk_ret=sk.ret.mean() if len(sk) else np.nan,
                                 v2_picks=Yp.v2.sum() / nd, fac_picks=Yp.fac.sum() / nd))
        print('seed', seed, 'done', flush=True)
    G = pd.DataFrame(rows); G.to_csv(f'{R}/runs_{TAG}.csv', index=False)
    pd.concat(daily, axis=1).to_csv(f'{R}/daily_{TAG}.csv')
    pd.concat([c.assign(rule=k[0], seed=k[1]) for k, c in curves.items()]).to_parquet(f'{R}/curves_{TAG}.parquet')
    print('wrote', TAG)
