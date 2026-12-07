"""hotfix backtest on the LIVE rule (SIMULATED): top 2% (s >= q98 of yesterday's scores), tiers 0.0425 x [0.5,1,1,1,2] by margin
(live edges 0.0065/0.0155/0.0292/0.0549), PURPLE 2nd flat 0.0425 leg when fp ('base' walk-forward, same seed) also picks
(2nd-leg curve impact as stackfp/eval.py), +30/-20/120 s stored ret, P&L per leg size*(ret+0.006)-0.0006, max 5 open,
FACTORY VETO: skip both legs when the busy_full detector P >= thr (fac2 OLD_s<seed> <= 1 Dec; det1202.py for 2 Dec), thr 0.2 or off.
2 Dec: extended cache to 17:30 UTC when EXT=1 (cache/scores2), else 00:00-12:57.
env SEEDS=1  VARS=V1F,V0,V1F_A,...  TAG
-> runs_<TAG>.csv, daily_<TAG>.csv, legs_<TAG>.parquet   (var names get '|f0.2' or '|off')
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/stackfp')
from eval import cap_keep, dd, impact, MULT, LIVE, BASE  # noqa: E402
H = '/root/aiden-bot/research/hotfix'; FX = '/root/aiden-bot/research/f1fix/cache'
RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'
SF = '/root/aiden-bot/research/stackfp/cache/scores'; F2 = '/root/aiden-bot/research/fac2/cache/scores'
EXT = bool(os.environ.get('EXT'))
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'),
       'D2': ('2026-12-02', '2026-12-02')}
D2H = (17.5 if EXT else 12.96) / 24
DAYS = pd.date_range('2026-10-30', '2026-12-02').strftime('%Y-%m-%d').tolist()
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]
VARS = os.environ.get('VARS', 'V1F,V0').split(',')
THR = [0.2, None]
TAG = os.environ.get('TAG', 's1')
M = pd.read_parquet(f'{H}/ext/cache/meta.parquet' if EXT else f'{FX}/meta.parquet',
                    columns=['mint', 'day', 'ts', 'ret', 'secs', 's_rsr_sol']).drop_duplicates('mint').set_index('mint')
def ndays(a, b): return sum(a <= d <= b for d in DAYS) - (1 - D2H if b >= '2026-12-02' else 0)

def src(v, seed, d):
    if d == '2026-12-02':
        return f'{H}/cache/scores2/{v}_s{seed}_{d}.parquet' if EXT else f'{H}/cache/scores/{v}_s{seed}_{d}.parquet'
    if v == 'V0':
        if d <= '2026-11-25': return f'{RW}/F1_s{seed}_{d}.parquet'
        if d <= '2026-11-29': return f'{E3}/STORED_s{seed}_{d}.parquet'
        return f'{F2}/F1_s{seed}_{d}.parquet'
    if v == 'base': return f'{SF}/base_s{seed}_{d}.parquet' if d <= '2026-11-29' else f'{F2}/base_s{seed}_{d}.parquet'
    if v == 'V1F': return f'{FX}/scores/V1F_s{seed}_{d}.parquet'
    return f'{H}/cache/scores/{v}_s{seed}_{d}.parquet'

def scores(v, seed):
    return pd.concat([pd.read_parquet(src(v, seed, d), columns=['mint', 'day', 's', 'cut']) for d in DAYS],
                     ignore_index=True).drop_duplicates('mint').set_index('mint')

def facp(seed):
    a = pd.read_parquet(f'/root/aiden-bot/research/fac2/cache/det/OLD_s{seed}.parquet', columns=['mint', 'p'])
    b = pd.read_parquet(f'{H}/cache/det/OLD_s{seed}_1202.parquet', columns=['mint', 'p'])
    return pd.concat([a, b]).drop_duplicates('mint').set_index('mint').p

def picks(v, seed, B, P):
    F = scores(v, seed)
    Y = F[F.s >= F.cut].copy().join(M[['ts', 'ret', 'secs', 's_rsr_sol']], how='inner'); Y = Y[np.isfinite(Y.ret)]
    Y['m1'] = Y.s - Y.cut
    b = B.reindex(Y.index); Y['fp'] = (b.s >= b.cut).to_numpy()
    Y['p'] = np.nan_to_num(P.reindex(Y.index).to_numpy(), nan=0.0)
    Y['secs'] = Y.secs.fillna(120)
    Y['tier'] = np.searchsorted(LIVE, Y.m1.to_numpy(), 'left'); Y['size1'] = BASE * MULT[Y.tier.to_numpy()]
    return Y.reset_index().sort_values('ts').reset_index(drop=True)

def legs(Y, thr):
    K = Y if thr is None else Y[Y.p < thr]
    A = pd.DataFrame({'mint': K.mint, 'day': K.day, 'ts': K.ts, 'secs': K.secs, 'ret': K.ret, 'size': K.size1, 'leg': 1, 'tier': K.tier})
    Q = K[K.fp.to_numpy()]
    V = 30.0 + Q.s_rsr_sol.fillna(0).to_numpy()
    g2, _, _ = impact(Q.ret.to_numpy() + 0.006, V, Q.size1.to_numpy(), np.full(len(Q), BASE))
    L = pd.concat([A, pd.DataFrame({'mint': Q.mint, 'day': Q.day, 'ts': Q.ts + 1e-3, 'secs': Q.secs, 'ret': g2 - 0.006,
                                    'size': BASE, 'leg': 2, 'tier': Q.tier})]).sort_values(['ts', 'leg'], kind='stable').reset_index(drop=True)
    L['sol'] = L['size'] * (L.ret + 0.006) - 0.0006
    L = L[cap_keep(L.ts.to_numpy(), L.secs.to_numpy(), L.mint.to_numpy())].reset_index(drop=True)
    L['rug'] = L.ret < -0.4; L['top'] = (L.leg == 1) & (L.tier == 4)
    return L

if __name__ == '__main__':
    rows, daily, allL, allY = [], [], [], []
    for seed in SEEDS:
        B = scores('base', seed); P = facp(seed)
        for v in VARS:
            try: Y = picks(v, seed, B, P)
            except FileNotFoundError as e: print('missing', v, seed, e); continue
            allY.append(Y.assign(var=v, seed=seed))
            for thr in THR:
                name = f'{v}|{"off" if thr is None else f"f{thr}"}'
                L = legs(Y, thr); allL.append(L.assign(var=name, seed=seed))
                for per, (a, b) in PER.items():
                    nd = ndays(a, b); K = L[(L.day >= a) & (L.day <= b)]; T = K[K.top]
                    rows.append(dict(var=name, seed=seed, per=per, sol_day=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()),
                                     buys_day=(K.leg == 1).sum() / nd, rug=100 * K[K.leg == 1].rug.mean(), top_n=len(T),
                                     top_rug=100 * T.rug.mean() if len(T) else np.nan))
                for d, K in L.groupby('day'):
                    T = K[K.top]
                    daily.append(dict(var=name, seed=seed, day=d, sol=K.sol.sum(), dd=dd(K.sol.to_numpy()), buys=(K.leg == 1).sum(),
                                      rug=100 * K[K.leg == 1].rug.mean(), top_n=len(T), top_rug=100 * T.rug.mean() if len(T) else np.nan))
    G = pd.DataFrame(rows); G.to_csv(f'{H}/runs_{TAG}.csv', index=False)
    pd.DataFrame(daily).to_csv(f'{H}/daily_{TAG}.csv', index=False)
    pd.concat(allL).to_parquet(f'{H}/legs_{TAG}.parquet'); pd.concat(allY).to_parquet(f'{H}/picks_{TAG}.parquet')
    pd.set_option('display.width', 220); pd.set_option('display.max_rows', 500)
    print(G.groupby(['per', 'var']).agg(sol=('sol_day', 'mean'), dd=('dd', 'mean'), ddw=('dd', 'min'), buys=('buys_day', 'mean'),
                                        rug=('rug', 'mean'), top_rug=('top_rug', 'mean')).round(3).to_string())
