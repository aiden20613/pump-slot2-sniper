"""Tighter F1 cutoffs (top 1% etc.) with the live rule otherwise unchanged. Walk-forward rugwave F1 scores (4 seeds),
stored +30/-20/120s results, tiers sizing, max-5-open cap.  P&L = size*(ret+0.006) - 0.0006."""
import glob, heapq, os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/exits2')
S = '/root/.hermes/cache/scratch/exits2'; RW = '/root/aiden-bot/research/rugwave'
EDG = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MULT = np.array([0.5, 1, 1, 1, 2])
TUNE = ('2026-11-02', '2026-11-16'); TUNE0 = ('2026-10-30', '2026-11-16'); TEST = ('2026-11-17', '2026-11-25')
DAYS = pd.date_range('2026-10-30', '2026-11-25').strftime('%Y-%m-%d').tolist()
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mint', 'ts', 'ret', 'secs']).drop_duplicates('mint').set_index('mint')

def cap_keep(ts, secs, k=5):
    keep = np.ones(len(ts), bool); h = []
    for i in range(len(ts)):
        t = ts[i] + 0.5
        while h and h[0] <= t: heapq.heappop(h)
        if len(h) >= k: keep[i] = False; continue
        heapq.heappush(h, ts[i] + 0.5 + secs[i])
    return keep

def dd(sol):
    c = np.cumsum(sol); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0

ALL = {}
for seed in (1, 2, 3, 4):
    P = pd.concat([pd.read_parquet(f'{RW}/scores/F1_s{seed}_{d}.parquet') for d in DAYS])
    P = P[P.s >= P.cut].copy(); J = T.reindex(P.mint)
    P['ts'] = J.ts.to_numpy(float); P['ret'] = J.ret.to_numpy(); P['secs'] = J.secs.fillna(120).to_numpy()
    ALL[seed] = P[P.ret.notna()].sort_values('ts').reset_index(drop=True)
pool = pd.concat(ALL.values()); tp = pool[(pool.day >= TUNE0[0]) & (pool.day <= TUNE0[1]) & (pool.s >= pool.cut99)]
E99 = np.quantile((tp.s - tp.cut99).to_numpy(), [.2, .4, .6, .8])

V = {  # name: (filter, size)
    'top 2% (NOW)':                 (lambda P: P.s >= P.cut,           lambda P: 0.0425 * MULT[np.searchsorted(EDG, P.s - P.cut, 'left')]),
    'top 2%, skip half-size tier':  (lambda P: P.s - P.cut > 0.0065,   lambda P: 0.0425 * MULT[np.searchsorted(EDG, P.s - P.cut, 'left')]),
    'top 2%, margin > 1.55 pts':    (lambda P: P.s - P.cut > 0.0155,   lambda P: 0.0425 * MULT[np.searchsorted(EDG, P.s - P.cut, 'left')]),
    'top 2%, margin > 2.92 pts':    (lambda P: P.s - P.cut > 0.0292,   lambda P: 0.0425 * MULT[np.searchsorted(EDG, P.s - P.cut, 'left')]),
    'top 1% (q99), same sizes':     (lambda P: P.s >= P.cut99,         lambda P: 0.0425 * MULT[np.searchsorted(EDG, P.s - P.cut, 'left')]),
    'top 1% (q99), own tiers':      (lambda P: P.s >= P.cut99,         lambda P: 0.0425 * MULT[np.searchsorted(E99, P.s - P.cut99, 'left')]),
    'top 1% (q99), flat 0.0425':    (lambda P: P.s >= P.cut99,         lambda P: np.full(len(P), 0.0425)),
    'top 1% (q99), own tiers x1.5': (lambda P: P.s >= P.cut99,         lambda P: 1.5 * 0.0425 * MULT[np.searchsorted(E99, P.s - P.cut99, 'left')]),
}
rows = []; curves = {}
for name, (flt, sz) in V.items():
    for seed, P in ALL.items():
        Y = P[flt(P).to_numpy()].copy(); Y['size'] = sz(Y); Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006
        Y = Y[cap_keep(Y.ts.to_numpy(), Y.secs.to_numpy())]
        if seed == 1: curves[name] = Y[['ts', 'sol']]
        for per, (a, b) in (('TEST', TEST), ('TUNE', TUNE), ('TUNE0', TUNE0)):
            K = Y[(Y.day >= a) & (Y.day <= b)]; nd = sum(a <= d <= b for d in DAYS)
            ds = K.groupby('day').sol.sum()
            rows.append(dict(v=name, seed=seed, per=per, sol=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()), worst=ds.min(),
                             n=len(K) / nd, rug=(K.ret < -.4).mean(), pb=K.ret.mean(), cap=K['size'].sum() / nd, ratio=0))
G = pd.DataFrame(rows)
A = G.groupby(['v', 'per']).agg(sol=('sol', 'mean'), dd=('dd', 'mean'), ddw=('dd', 'min'), worst=('worst', 'mean'), n=('n', 'mean'),
                                rug=('rug', 'mean'), pb=('pb', 'mean'), cap=('cap', 'mean')).reset_index()
f = lambda v, p, c: A[(A.v == v) & (A.per == p)][c].iloc[0]
out = ['SIMULATED walk-forward, F1 (live model) scores, 4 seeds, exits +30/-20/120 s, max 5 open. TEST 17-25 Nov, TUNE 2-16 Nov.',
       f"{'option':30s} TEST/d   DD    wDD  wDay buys/d rug% perbuy SOLin/d | TUNE/d   DD    wDD | SOL/d per 1 DD (TEST, TUNE)"]
for v in sorted(V, key=lambda v: -f(v, 'TEST', 'dd')):
    out.append(f"{v:30s} {f(v,'TEST','sol'):+.3f} {f(v,'TEST','dd'):+.3f} {f(v,'TEST','ddw'):+.3f} {f(v,'TEST','worst'):+.2f} {f(v,'TEST','n'):5.0f} "
               f"{f(v,'TEST','rug')*100:4.1f} {f(v,'TEST','pb')*100:+5.1f}% {f(v,'TEST','cap'):6.1f} | {f(v,'TUNE','sol'):+.3f} {f(v,'TUNE','dd'):+.3f} {f(v,'TUNE','ddw'):+.3f} | "
               f"{f(v,'TEST','sol')/-f(v,'TEST','dd'):.2f}, {f(v,'TUNE','sol')/-f(v,'TUNE','dd'):.2f}")
better = G.pivot_table(index=['v', 'seed'], columns='per', values='dd')
base = better.xs('top 2% (NOW)', level='v')
for v in V:
    if v == 'top 2% (NOW)': continue
    b = better.xs(v, level='v')
    out.append(f"{v:30s} DD better than NOW on seeds: TEST {(b.TEST > base.TEST).sum()}/4, TUNE {(b.TUNE > base.TUNE).sum()}/4")
out.append(f'q99 own tier edges (TUNE): {np.round(E99, 4).tolist()}')
os.makedirs('/root/aiden-bot/research/tight', exist_ok=True)
open('/root/aiden-bot/research/tight/report.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
pd.concat({k: v.assign(c=v.sol.cumsum()) for k, v in curves.items()}).to_parquet('/root/aiden-bot/research/tight/curves_s1.parquet')
