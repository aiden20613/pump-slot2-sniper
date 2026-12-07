"""skidea backtest on the LIVE rule (SIMULATED), = hotfix/eval.py (EXT=1: 2 Dec to 17:30 UTC) with the skadoosh-borrowed ideas:
  BASE   V1F|f0.2 : V1F picks (s >= q98 of yesterday's own scores), tiers 0.0425 x [0.5,1,1,1,2] by margin (live edges), PURPLE 2nd flat
         0.0425 leg when fp also picks (2nd-leg impact as stackfp), factory veto P>=0.2 skips both legs, max 5 open,
         P&L/leg = size*(ret+0.006)-0.0006, ret = stored +30/-20/120 s slot-2 result.
  I4     consensus: V1F AND a 2nd model must pick (fp / V0 / V1F trained on the I1 late-fill target), veto 0.2, purple as live.
  I5a    rolling factory cut: skip picks whose factory P is in the top X% of the factory P of V1F's picks in the previous 24 h
         (window [t-24h, t), all V1F picks before any veto; < 50 picks in the window -> fixed 0.2 veto). Replaces the 0.2 veto
         ('|fq<X>') or is added on top of it ('|f0.2+fq<X>').
  I5b    deep-loss model P(ret<-0.4) (deep.py), same rolling top-X% skip ('|dq<X>' replaces the veto, '|f0.2+dq<X>' adds).
  I1/I2  new scorers V1F_L3 (late-fill target), V1F_NC (name-copy inputs), V1F_L3NC: same live rule, veto 0.2.
NO LOOK-AHEAD: scores/cutoffs from walk-forward models (train days < D-1, cutoff = q98 of D-1), factory/deep P from models trained on
days < D-1, rolling quantiles use only earlier picks.
env SEEDS=1  TAG  RULES=comma list (default all that have data)
-> runs_<TAG>.csv, daily_<TAG>.csv, legs_<TAG>.parquet
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/stackfp')
from eval import cap_keep, dd, impact, MULT, LIVE, BASE  # noqa: E402
K = '/root/aiden-bot/research/skidea'; H = '/root/aiden-bot/research/hotfix'; FX = '/root/aiden-bot/research/f1fix/cache'
RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'
SF = '/root/aiden-bot/research/stackfp/cache/scores'; F2 = '/root/aiden-bot/research/fac2/cache/scores'
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'),
       'D2': ('2026-12-02', '2026-12-02')}
D2H = 17.5 / 24
DAYS = pd.date_range('2026-10-30', '2026-12-02').strftime('%Y-%m-%d').tolist()
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]
TAG = os.environ.get('TAG', 's1')
M = pd.read_parquet(f'{H}/ext/cache/meta.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs', 's_rsr_sol']).drop_duplicates('mint').set_index('mint')
def ndays(a, b): return sum(a <= d <= b for d in DAYS) - (1 - D2H if b >= '2026-12-02' else 0)

def src(v, seed, d):
    if v in ('V1F', 'V0', 'base') and d == '2026-12-02': return f'{H}/cache/scores2/{v}_s{seed}_{d}.parquet'
    if v == 'V0':
        if d <= '2026-11-25': return f'{RW}/F1_s{seed}_{d}.parquet'
        if d <= '2026-11-29': return f'{E3}/STORED_s{seed}_{d}.parquet'
        return f'{F2}/F1_s{seed}_{d}.parquet'
    if v == 'base': return f'{SF}/base_s{seed}_{d}.parquet' if d <= '2026-11-29' else f'{F2}/base_s{seed}_{d}.parquet'
    if v == 'V1F': return f'{FX}/scores/V1F_s{seed}_{d}.parquet'
    return f'{K}/cache/scores/{v}_s{seed}_{d}.parquet'

def scores(v, seed):
    return pd.concat([pd.read_parquet(src(v, seed, d), columns=['mint', 'day', 's', 'cut']) for d in DAYS],
                     ignore_index=True).drop_duplicates('mint').set_index('mint')

def facp(seed):
    a = pd.read_parquet(f'/root/aiden-bot/research/fac2/cache/det/OLD_s{seed}.parquet', columns=['mint', 'p'])
    b = pd.read_parquet(f'{H}/cache/det/OLD_s{seed}_1202.parquet', columns=['mint', 'p'])
    return pd.concat([a, b]).drop_duplicates('mint').set_index('mint').p

def deepp(seed):
    f = f'{K}/cache/deep/DL_s{seed}.parquet'
    return pd.read_parquet(f, columns=['mint', 'p']).drop_duplicates('mint').set_index('mint').p if os.path.exists(f) else None

def agree(F, idx):
    b = F.reindex(idx); return (b.s >= b.cut).to_numpy()

def roll_q(ts, x, q, fallback, minn=50):
    """threshold per pick = q-quantile of x over picks with ts in [t-24h, t) (earlier picks only)."""
    o = np.empty(len(ts)); lo = np.searchsorted(ts, ts - 86400, 'left'); hi = np.searchsorted(ts, ts, 'left')
    for i in range(len(ts)):
        w = x[lo[i]:hi[i]]; o[i] = np.quantile(w, q) if len(w) >= minn else fallback
    return o

def picks(v, seed, extra):
    F = scores(v, seed)
    Y = F[F.s >= F.cut].copy().join(M[['ts', 'ret', 'secs', 's_rsr_sol']], how='inner'); Y = Y[np.isfinite(Y.ret)]
    Y['m1'] = Y.s - Y.cut
    Y['fp'] = agree(extra['base'], Y.index)
    for k, G in extra.items():
        if k != 'base' and not k.startswith('_') and G is not None: Y['ag_' + k] = agree(G, Y.index)
    Y['p'] = np.nan_to_num(extra['_P'].reindex(Y.index).to_numpy(), nan=0.0)
    if extra['_DL'] is not None: Y['dl'] = np.nan_to_num(extra['_DL'].reindex(Y.index).to_numpy(), nan=0.0)
    Y['secs'] = Y.secs.fillna(120)
    Y['tier'] = np.searchsorted(LIVE, Y.m1.to_numpy(), 'left'); Y['size1'] = BASE * MULT[Y.tier.to_numpy()]
    Y = Y.reset_index().sort_values('ts').reset_index(drop=True)
    ts = Y.ts.to_numpy(np.float64)
    for q in (10, 15, 20, 30):
        Y[f'fq{q}'] = Y.p.to_numpy() >= roll_q(ts, Y.p.to_numpy(), 1 - q / 100, 0.2)
        if 'dl' in Y: Y[f'dq{q}'] = Y.dl.to_numpy() >= roll_q(ts, Y.dl.to_numpy(), 1 - q / 100, np.inf)
    return Y

def legs(K_):
    A = pd.DataFrame({'mint': K_.mint, 'day': K_.day, 'ts': K_.ts, 'secs': K_.secs, 'ret': K_.ret, 'size': K_.size1, 'leg': 1, 'tier': K_.tier})
    Q = K_[K_.fp.to_numpy()]
    V = 30.0 + Q.s_rsr_sol.fillna(0).to_numpy()
    g2, _, _ = impact(Q.ret.to_numpy() + 0.006, V, Q.size1.to_numpy(), np.full(len(Q), BASE))
    L = pd.concat([A, pd.DataFrame({'mint': Q.mint, 'day': Q.day, 'ts': Q.ts + 1e-3, 'secs': Q.secs, 'ret': g2 - 0.006,
                                    'size': BASE, 'leg': 2, 'tier': Q.tier})]).sort_values(['ts', 'leg'], kind='stable').reset_index(drop=True)
    L['sol'] = L['size'] * (L.ret + 0.006) - 0.0006
    L = L[cap_keep(L.ts.to_numpy(), L.secs.to_numpy(), L.mint.to_numpy())].reset_index(drop=True)
    L['rug'] = L.ret < -0.4; L['top'] = (L.leg == 1) & (L.tier == 4)
    return L

def rules(Y):
    """name -> keep mask on V1F-family picks Y."""
    v = Y.p.to_numpy() < 0.2
    R = {'f0.2': v, 'off': np.ones(len(Y), bool)}
    for q in (10, 15, 20, 30):
        R[f'fq{q}'] = ~Y[f'fq{q}'].to_numpy(); R[f'f0.2+fq{q}'] = v & ~Y[f'fq{q}'].to_numpy()
        if f'dq{q}' in Y: R[f'dq{q}'] = ~Y[f'dq{q}'].to_numpy(); R[f'f0.2+dq{q}'] = v & ~Y[f'dq{q}'].to_numpy()
    for c in Y.columns:
        if c.startswith('ag_'): R[f'f0.2+{c}'] = v & Y[c].to_numpy()
    R['f0.2+ag_fp'] = v & Y.fp.to_numpy()
    return R

if __name__ == '__main__':
    VARS = os.environ.get('VARS', 'V1F').split(',')
    AG = [a for a in os.environ.get('AG', 'V0,V1F_L3').split(',') if a]
    rows, daily, allL, allY = [], [], [], []
    for seed in SEEDS:
        extra = {'base': scores('base', seed), '_P': facp(seed), '_DL': deepp(seed)}
        for a in AG:
            try: extra[a] = scores(a, seed)
            except FileNotFoundError: extra[a] = None
        for v in VARS:
            try: Y = picks(v, seed, {k: x for k, x in extra.items() if k != v})
            except FileNotFoundError as e: print('missing', v, seed, e); continue
            RR = rules(Y)
            if v != 'V1F': RR = {k: x for k, x in RR.items() if k in ('f0.2', 'f0.2+dq10', 'f0.2+dq15', 'f0.2+dq20')}
            if os.environ.get('ONLY'): RR = {k: x for k, x in RR.items() if f'{v}|{k}' in os.environ['ONLY'].split(',')}
            allY.append(Y[['mint', 'day', 'ts', 'ret', 'tier', 'p', 'fp']].assign(seed=seed, scorer=v,
                        **{'k_' + rn: keep for rn, keep in RR.items()}))
            for rn, keep in RR.items():
                name = f'{v}|{rn}'
                L = legs(Y[keep]); allL.append(L.assign(var=name, seed=seed))
                for per, (a, b) in PER.items():
                    nd = ndays(a, b); Kp = L[(L.day >= a) & (L.day <= b)]; T = Kp[Kp.top]
                    rows.append(dict(var=name, seed=seed, per=per, sol_day=Kp.sol.sum() / nd, dd=dd(Kp.sol.to_numpy()),
                                     buys_day=(Kp.leg == 1).sum() / nd, rug=100 * Kp[Kp.leg == 1].rug.mean(), top_n=len(T),
                                     top_rug=100 * T.rug.mean() if len(T) else np.nan))
                for d, Kp in L.groupby('day'):
                    T = Kp[Kp.top]
                    daily.append(dict(var=name, seed=seed, day=d, sol=Kp.sol.sum(), dd=dd(Kp.sol.to_numpy()), buys=(Kp.leg == 1).sum(),
                                      rug=100 * Kp[Kp.leg == 1].rug.mean(), top_n=len(T), top_rug=100 * T.rug.mean() if len(T) else np.nan))
    G = pd.DataFrame(rows); G.to_csv(f'{K}/runs_{TAG}.csv', index=False)
    pd.DataFrame(daily).to_csv(f'{K}/daily_{TAG}.csv', index=False)
    pd.concat(allL).to_parquet(f'{K}/legs_{TAG}.parquet'); pd.concat(allY).to_parquet(f'{K}/picks_{TAG}.parquet')
    pd.set_option('display.width', 220); pd.set_option('display.max_rows', 500)
    print(G.groupby(['per', 'var']).agg(sol=('sol_day', 'mean'), dd=('dd', 'mean'), ddw=('dd', 'min'), buys=('buys_day', 'mean'),
                                        rug=('rug', 'mean')).round(3).to_string())
