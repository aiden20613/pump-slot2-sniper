"""Tighter cutoffs (top 1% = q99, margin filters) on the exit rules, with F1 retrained per exit (research/exits2 scores),
4 seeds, tiers (edges = TUNE quintiles of each variant's own margin), max-5-open cap. Also 'old picks' = current F1 scores
with the new exit. P&L = size*(ret+0.006) - 0.0006."""
import glob, heapq, os, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/exits2'; RW = '/root/aiden-bot/research/rugwave'; O = '/root/aiden-bot/research/tight'
MULT = np.array([0.5, 1, 1, 1, 2]); LIVE = np.array([0.0065, 0.0155, 0.0292, 0.0549])
TUNE0 = ('2026-10-30', '2026-11-16'); TUNE = ('2026-11-02', '2026-11-16'); TEST = ('2026-11-17', '2026-11-25')
DAYS = pd.date_range('2026-10-30', '2026-11-25').strftime('%Y-%m-%d').tolist()
NAME = {'BASE': '+30/-20/2m', 'A': '+100/-60/2m', 'B': '+100/-60/5m', 'C': '+50/-30/5m', 'D': '+30/-20/5m'}
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint', 'ts', 'ret', 'secs'])
SM = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/sim/*.parquet'))])
T = T.merge(SM, on='mid', how='left').drop_duplicates('mint').set_index('mint')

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

def load(model, rule, seed):   # model: 'BASE' (current F1) or retrained rule; rule: exit used for trading
    fs = [f'{RW}/scores/F1_s{seed}_{d}.parquet' if model == 'BASE' else f'{S}/scores/{model}_s{seed}_{d}.parquet' for d in DAYS]
    P = pd.concat([pd.read_parquet(f) for f in fs]); P = P[P.s >= P.cut].copy(); J = T.reindex(P.mint)
    P['ts'] = J.ts.to_numpy(float)
    P['ret'] = J[f'ret_{rule}'].fillna(J.ret).to_numpy(); P['secs'] = J[f'secs_{rule}'].fillna(J.secs).fillna(120).to_numpy()
    return P[np.isfinite(P.ret)].sort_values('ts').reset_index(drop=True)

FILT = {'top 2%': lambda P: P.s >= P.cut, 'top 1%': lambda P: P.s >= P.cut99,
        'top 2% skip half tier': None}   # None = margin above the 20% quintile of TUNE margins
rows = []; curves = {}
for rule in NAME:
    for model in (['BASE'] if rule == 'BASE' else [rule, 'BASE']):
        tag = f"{NAME[rule]} {'retrained' if model != 'BASE' else ('NOW' if rule == 'BASE' else 'old picks')}"
        Ps = {s: load(model, rule, s) for s in (1, 2, 3, 4)}
        pool = pd.concat(Ps.values()); tp = pool[(pool.day >= TUNE0[0]) & (pool.day <= TUNE0[1])]
        for fname in FILT:
            if fname == 'top 1%':
                q = tp[tp.s >= tp.cut99]; ref = 'cut99'
            else:
                q = tp; ref = 'cut'
            edges = LIVE if (model == 'BASE' and ref == 'cut') else np.quantile((q.s - q[ref]).to_numpy(), [.2, .4, .6, .8])
            for seed, P in Ps.items():
                m = (P.s - P[ref]).to_numpy()
                keep = (P.s >= P[ref]).to_numpy() if fname != 'top 2% skip half tier' else (m > edges[0])
                Y = P[keep].copy(); Y['size'] = 0.0425 * MULT[np.searchsorted(edges, (Y.s - Y[ref]).to_numpy(), 'left')]
                Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006
                Y = Y[cap_keep(Y.ts.to_numpy(), Y.secs.to_numpy())]
                if seed == 1: curves[f'{tag} | {fname}'] = Y[['ts', 'sol']].assign(c=Y.sol.cumsum())
                for per, (a, b) in (('TEST', TEST), ('TUNE', TUNE)):
                    K = Y[(Y.day >= a) & (Y.day <= b)]; nd = sum(a <= d <= b for d in DAYS)
                    rows.append(dict(exit=NAME[rule], model=tag, f=fname, seed=seed, per=per, sol=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()),
                                     n=len(K) / nd, rug=(K.ret < -.4).mean(), pb=K.ret.mean(), inv=K['size'].sum() / nd))
G = pd.DataFrame(rows); G.to_csv(f'{O}/runs_exits.csv', index=False)
A = G.groupby(['model', 'f', 'per']).agg(sol=('sol', 'mean'), dd=('dd', 'mean'), ddw=('dd', 'min'), n=('n', 'mean'), rug=('rug', 'mean'),
                                         pb=('pb', 'mean'), inv=('inv', 'mean')).reset_index()
g = lambda k, f, p, c: A[(A.model == k) & (A.f == f) & (A.per == p)][c].iloc[0]
keys = sorted({(r.model, r.f) for r in A.itertuples()}, key=lambda k: -g(*k, 'TEST', 'dd'))
out = ['SIMULATED walk-forward, 4 seeds, tiers 0.0425 x [0.5,1,1,1,2] (edges per option from TUNE), max 5 open. TEST 17-25 Nov, TUNE 2-16 Nov.',
       f"{'exit / model / filter':45s} TEST/d   DD    wDD  buys/d rug% perbuy | TUNE/d   DD    | SOL/d per 1 DD (TEST, TUNE)"]
for k in keys:
    out.append(f"{k[0]+' | '+k[1]:45s} {g(*k,'TEST','sol'):+.3f} {g(*k,'TEST','dd'):+.3f} {g(*k,'TEST','ddw'):+.3f} {g(*k,'TEST','n'):5.0f} "
               f"{g(*k,'TEST','rug')*100:4.1f} {g(*k,'TEST','pb')*100:+5.1f}% | {g(*k,'TUNE','sol'):+.3f} {g(*k,'TUNE','dd'):+.3f} | "
               f"{g(*k,'TEST','sol')/-g(*k,'TEST','dd'):.2f}, {g(*k,'TUNE','sol')/-g(*k,'TUNE','dd'):.2f}")
open(f'{O}/report_exits.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
pd.concat(curves).to_parquet(f'{O}/curves_exits_s1.parquet')
