"""Stage 3/4: defences vs V1F baseline, live rule (tiers 0.5/1/1/1/2 x 0.0425 by margin, max 5 open, no purple leg),
P&L per buy = size*(ret+0.006)-0.0006. env SEEDS=1  TAG=s1
 A_<def>   skip pick if any early buyer is a trap under <def> (grid T<n>_<r>, L<n>_<s>, FSL; chosen on TUNE only)
 B         V1F + 7 wallet own-PnL inputs, retrained nightly (wf_b.py)
 D_<def>   no 2x tier when a trap sign is present (sizing only)
 A+B, B+D  (with the TUNE-chosen def)
-> runs_<TAG>.csv, legs_<TAG>.parquet, report_<TAG>.txt"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/traps')
from common import *
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]; TAG = os.environ.get('TAG', 's1')
H4 = (1796391262 - 1796342400) / 86400   # 4 Dec covered to ~13:34 UTC (paper outcomes end 13:44, minus 10 min)
T4END = 1796391262
NDAYS = {'TUNE': 18, 'TEST': 9, 'NEW': 6, 'D2-4': 2 + H4}
M = outcomes()
M = M[~((M.day == '2026-12-04') & (M.ts > T4END))]
P = pd.read_parquet(f'{C}/pit.parquet', columns=['mint', 'early_sol', 'n_past', 'm_ret', 'lose_sh', 'same_n24'])
P = P[P.mint.isin(M.index)]
FL = trap_flags(P); DEFS = list(FL)
days = [d for d in pd.date_range('2026-10-30', '2026-12-04').strftime('%Y-%m-%d')]
def stats(Y, per):
    a, b = PER[per]; K = Y[(Y.day >= a) & (Y.day <= b)]; nd = NDAYS[per]
    return dict(sol_day=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()), buys_day=len(K) / nd, rug=100 * K.rug.mean() if len(K) else np.nan,
                pct=100 * K.sol.sum() / K['size'].sum() if len(K) else np.nan, sol=K.sol.sum(), n2x=int((K['size'] > 0.06).sum()))
rows, legs = [], []
for s in SEEDS:
    base = picks(scores('V1F', s, days), M); bb = scores('B', s, days)
    Bp = picks(bb, M) if bb is not None else None
    V = {'V1F': sim(base)}
    for k in DEFS:
        fl = base.mint.isin(FL[k]).to_numpy()
        V[f'A_{k}'] = sim(base, skip=fl); V[f'D_{k}'] = sim(base, no2x=fl)
    if Bp is not None:
        V['B'] = sim(Bp)
        for k in DEFS:
            fb = Bp.mint.isin(FL[k]).to_numpy()
            V[f'A+B_{k}'] = sim(Bp, skip=fb); V[f'B+D_{k}'] = sim(Bp, no2x=fb)
    for v, Y in V.items():
        legs.append(Y[['mint', 'day', 'ts', 'ret', 'size', 'sol', 'rug']].assign(var=v, seed=s))
        for per in PER: rows.append(dict(var=v, seed=s, per=per, **stats(Y, per)))
G = pd.DataFrame(rows); G.to_csv(f'{R}/runs_{TAG}.csv', index=False)
pd.concat(legs).to_parquet(f'{R}/legs_{TAG}.parquet')
# ranking: TUNE+TEST worst-of-periods DD (worst seed), then profit; pass rule vs V1F per seed
W = G.pivot_table(index=['var', 'seed'], columns='per', values=['sol_day', 'dd', 'sol'])
b = W.xs('V1F', level='var')
out = []
for v in G['var'].unique():
    w = W.xs(v, level='var')
    better = ((w['dd']['TUNE'] > b['dd']['TUNE'] + 1e-9) & (w['dd']['TEST'] > b['dd']['TEST'] + 1e-9) &
              (w['sol']['TUNE'] + w['sol']['TEST'] >= 0.9 * (b['sol']['TUNE'] + b['sol']['TEST'])))
    out.append(dict(var=v, ddTT_worst=min(w['dd']['TUNE'].min(), w['dd']['TEST'].min()),
                    tune_day=w['sol_day']['TUNE'].mean(), tune_dd=w['dd']['TUNE'].mean(), test_day=w['sol_day']['TEST'].mean(), test_dd=w['dd']['TEST'].mean(),
                    new_day=w['sol_day']['NEW'].mean(), new_dd=w['dd']['NEW'].mean(), d24_day=w['sol_day']['D2-4'].mean(), d24_dd=w['dd']['D2-4'].mean(),
                    prof_TT=100 * (w['sol']['TUNE'] + w['sol']['TEST']).sum() / (b['sol']['TUNE'] + b['sol']['TEST']).sum(),
                    pass_seeds=int(better.sum()), n_seeds=len(w)))
O = pd.DataFrame(out).sort_values(['ddTT_worst', 'tune_day'], ascending=[False, False])
O.round(3).to_csv(f'{R}/rank_{TAG}.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(O.round(3).to_string(index=False))
