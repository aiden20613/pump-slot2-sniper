"""f1fix backtest on the LIVE rule (SIMULATED): F1-style top 2% (s >= cut = q98 of yesterday's scores; hourly variants: rolling
q98 of the last 24 h out-of-sample scores), tiers 0.0425 x [0.5,1,1,1,2] by margin s - cut (live edges 0.0065/0.0155/0.0292/0.0549),
PURPLE 2nd flat 0.0425 leg when fp (paper fp walk-forward, same seed) also picks the coin (2nd-leg curve impact as stackfp/eval.py),
+30/-20/120 s stored ret, P&L per leg size*(ret+0.006)-0.0006, max 5 open.
env SEEDS=1  VARS=V0,V1,V4t  PERS=NEW,D2  TAG
-> runs_<TAG>.csv (per variant/seed/period), daily_<TAG>.csv, legs_<TAG>.parquet
"""
import os, sys, glob, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/stackfp')
from eval import cap_keep, dd, impact, MULT, LIVE, BASE
R = '/root/aiden-bot/research/f1fix'; C = f'{R}/cache'
RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'
SF = '/root/aiden-bot/research/stackfp/cache/scores'; F2 = '/root/aiden-bot/research/fac2/cache/scores'
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'),
       'D2': ('2026-12-02', '2026-12-02'), 'NEW+D2': ('2026-11-26', '2026-12-02'), 'H3': ('2026-11-30', '2026-12-02')}
D2H = 12.96 / 24  # 2 Dec covers 00:00-12:57:30 UTC
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]
VARS = os.environ.get('VARS', 'V0,V1,V4t').split(',')
PERS = os.environ.get('PERS', 'NEW,D2,NEW+D2').split(',')
TAG = os.environ.get('TAG', 'quick')
M = pd.read_parquet(f'{C}/meta.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs', 's_rsr_sol']).set_index('mint')
d0 = min(PER[p][0] for p in PERS); d1 = max(PER[p][1] for p in PERS)
DAYS = [d for d in pd.date_range('2026-10-30', '2026-12-02').strftime('%Y-%m-%d') if d0 <= d <= d1]
def ndays(a, b): return sum(a <= d <= b for d in DAYS) - (1 - D2H if b >= '2026-12-02' else 0)

def stored(pref, seed, d):
    if pref == 'V0':
        if d <= '2026-11-25': return f'{RW}/F1_s{seed}_{d}.parquet'
        if d <= '2026-11-29': return f'{E3}/STORED_s{seed}_{d}.parquet'
        if d <= '2026-12-01': return f'{F2}/F1_s{seed}_{d}.parquet'
    if pref == 'base':
        if d <= '2026-11-29': return f'{SF}/base_s{seed}_{d}.parquet'
        if d <= '2026-12-01': return f'{F2}/base_s{seed}_{d}.parquet'
    return f'{C}/scores/{pref}_s{seed}_{d}.parquet'

def scores(v, seed):
    if v in ('V2', 'V3', 'V5tH', 'V5wH', 'V4tH'):   # hourly: rolling 24 h q98 of OOS scores
        H = pd.read_parquet(f'{C}/hr/{v}_s{seed}.parquet').sort_values('ts').reset_index(drop=True)
        hrs = np.sort(H.hour.unique()); cuts = {}
        for T in hrs:
            w = H.s[(H.ts >= T - 86400) & (H.ts < T)]
            cuts[T] = np.quantile(w, 0.98) if T - hrs[0] >= 86400 else np.nan
        H['cut'] = H.hour.map(cuts); H['day'] = pd.to_datetime(H.ts, unit='s').dt.strftime('%Y-%m-%d')
        H = H[H.cut.notna() & H.day.isin(DAYS)]
        return H.drop_duplicates('mint').set_index('mint')[['day', 's', 'cut']]
    return pd.concat([pd.read_parquet(stored(v, seed, d)) for d in DAYS], ignore_index=True).drop_duplicates('mint').set_index('mint')

def seed_legs(v, seed, B):
    F = scores(v, seed)
    Y = F[F.s >= F.cut].copy()
    Y = Y.join(M[['ts', 'ret', 'secs', 's_rsr_sol']], how='inner'); Y = Y[np.isfinite(Y.ret)]
    Y['m1'] = Y.s - Y.cut
    b = B.reindex(Y.index); Y['fp'] = (b.s >= b.cut).to_numpy()
    Y['secs'] = Y.secs.fillna(120)
    Y['size1'] = BASE * MULT[np.searchsorted(LIVE, Y.m1.to_numpy(), 'left')]
    Y = Y.reset_index().sort_values('ts').reset_index(drop=True)
    A = pd.DataFrame({'mint': Y.mint, 'day': Y.day, 'ts': Y.ts, 'secs': Y.secs, 'ret': Y.ret, 'size': Y.size1, 'leg': 1})
    Q = Y[Y.fp.to_numpy()]
    V = 30.0 + Q.s_rsr_sol.fillna(0).to_numpy()
    g2, _, _ = impact(Q.ret.to_numpy() + 0.006, V, Q.size1.to_numpy(), np.full(len(Q), BASE))
    L = pd.concat([A, pd.DataFrame({'mint': Q.mint, 'day': Q.day, 'ts': Q.ts + 1e-3, 'secs': Q.secs, 'ret': g2 - 0.006,
                                    'size': BASE, 'leg': 2})]).sort_values(['ts', 'leg'], kind='stable').reset_index(drop=True)
    L['sol'] = L['size'] * (L.ret + 0.006) - 0.0006
    L = L[cap_keep(L.ts.to_numpy(), L.secs.to_numpy(), L.mint.to_numpy())].reset_index(drop=True)
    L['rug'] = L.ret < -0.4; L['top'] = (L.leg == 1) & (L['size'] > BASE * 1.5)
    return L, F

if __name__ == '__main__':
    rows, daily, legs = [], [], []
    for seed in SEEDS:
        B = pd.concat([pd.read_parquet(stored('base', seed, d)) for d in DAYS], ignore_index=True).drop_duplicates('mint').set_index('mint')
        for v in VARS:
            try: L, F = seed_legs(v, seed, B)
            except FileNotFoundError as e: print('missing', v, seed, e); continue
            legs.append(L.assign(var=v, seed=seed))
            for per in PERS:
                a, b = PER[per]; nd = ndays(a, b); K = L[(L.day >= a) & (L.day <= b)]; T = K[K.top]
                rows.append(dict(var=v, seed=seed, per=per, sol_day=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()), buys_day=(K.leg == 1).sum() / nd,
                                 legs_day=len(K) / nd, rug=100 * K[K.leg == 1].rug.mean(), top_n=len(T), top_rug=100 * T.rug.mean() if len(T) else np.nan,
                                 pct_buy=100 * K.sol.sum() / K['size'].sum()))
            for d, K in L.groupby('day'):
                T = K[K.top]
                daily.append(dict(var=v, seed=seed, day=d, sol=K.sol.sum(), dd=dd(K.sol.to_numpy()), buys=(K.leg == 1).sum(),
                                  rug=100 * K[K.leg == 1].rug.mean(), top_n=len(T), top_rug=100 * T.rug.mean() if len(T) else np.nan))
    G = pd.DataFrame(rows); G.to_csv(f'{R}/runs_{TAG}.csv', index=False)
    Dd = pd.DataFrame(daily); Dd.to_csv(f'{R}/daily_{TAG}.csv', index=False)
    pd.concat(legs).to_parquet(f'{R}/legs_{TAG}.parquet')
    pd.set_option('display.width', 200)
    print(G.groupby(['per', 'var']).agg(sol_day=('sol_day', 'mean'), dd_mean=('dd', 'mean'), dd_worst=('dd', 'min'), buys=('buys_day', 'mean'),
                                        rug=('rug', 'mean'), top_rug=('top_rug', 'mean'), pct=('pct_buy', 'mean')).round(3).to_string())
