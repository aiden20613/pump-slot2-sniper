"""V1F (no purple/factory), fixed 0.025 line (tonight's rule) and dynamic q98: TIER sizing (0.5/1/1/1/2 x base) vs FLAT sizing.
Flat at the same base (0.06375) and flat at the tier rule's average size (same money in play). 4 seeds, live size 1.5x."""
import numpy as np, pandas as pd
C = '/root/aiden-bot/research/f1fix/cache'
M = pd.read_parquet(f'{C}/meta.parquet', columns=['mint', 'ts', 'ret']).drop_duplicates('mint').set_index('mint')
E = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MU = np.array([.5, 1, 1, 1, 2]); B = 0.06375
days = pd.date_range('2026-10-30', '2026-12-02').strftime('%Y-%m-%d')
PER = {'TUNE 30Oct-16Nov': ('2026-10-30', '2026-11-16', 18), 'TEST 17-25Nov': ('2026-11-17', '2026-11-25', 9),
       'NEW 26Nov-1Dec': ('2026-11-26', '2026-12-01', 6), '2 Dec*': ('2026-12-02', '2026-12-02', 17.5 / 24)}
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0
S = {}
for s in (1, 2, 3, 4):
    S[s] = pd.concat([pd.read_parquet(f'{C}/scores/V1F_s{s}_{d}.parquet') for d in days]).set_index('mint').join(M, how='inner').dropna(subset=['ret']).sort_values('ts')
def sel(x, line):
    cut = pd.Series(0.025, index=x.index) if line.startswith('fixed') else x.cut
    k = x[x.s >= cut]; return k, (k.s - cut[k.index]).to_numpy()
for line in ('fixed 0.025', 'dynamic q98'):
    AV = float(np.mean([MU[np.searchsorted(E, sel(S[s], line)[1], 'left')].mean() for s in S]))
    print(f'\n### line {line}: tier average multiplier {AV:.2f} -> same-money flat size {B*AV:.4f}')
    for p, (a, b, nd) in PER.items():
        print(f'== {p}   SOL/day | worst drop mean (worst seed) | profit/|drop|')
        for lab in ('tiers (live)', f'flat {B:.4f}', f'flat {B*AV:.4f} same money'):
            r = []
            for s in S:
                x = S[s]; x = x[(x.day >= a) & (x.day <= b)]; k, m = sel(x, line)
                sz = B * MU[np.searchsorted(E, m, 'left')] if lab.startswith('tiers') else np.full(len(k), B * AV if 'same' in lab else B)
                sol = sz * (k.ret.to_numpy() + 0.006) - 0.0006
                r.append((sol.sum() / nd, dd(sol)))
            r = np.array(r); print(f'  {lab:28s} {r[:,0].mean():+.2f}  {r[:,1].mean():+.2f} ({r[:,1].min():+.2f})  {r[:,0].mean()*nd/abs(r[:,1].mean()):.1f}x')
