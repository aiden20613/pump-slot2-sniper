"""rwfix evaluation: each variant (V1F retrained with new repeat-wallet inputs) vs BASE (facgate ALL = live V1F rule), per seed.
Lines: q98 of yesterday's own scores (live rule) and fixed 0.025 ('<VAR>@25').
Live rule sim (facgate fg.sim = traps common): tiers 0.5/1/1/1/2 x 0.0425 by margin (edges 0.0065/0.0155/0.0292/0.0549),
max 5 open (slot freed at ts + 0.5 + secs), P&L = size*(ret+0.006)-0.0006.
env SEEDS=1 TAG=s1 VARS=A,B,...   -> runs_<TAG>.csv legs_<TAG>.parquet rank_<TAG>.csv report_<TAG>.txt"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); import fg
from fg import load_g, picks_rule, sim, stats, PER, DAYS
R = '/root/aiden-bot/research/rwfix'; RC = f'{R}/cache'
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]; TAG = os.environ.get('TAG', 's1')
VARS = os.environ.get('VARS', 'A,B,D,A+C,B+C,D+C,R0').split(',')
def load(var, seed):
    out = []
    for d in DAYS:
        f = (f'{fg.C}/scores/ALL_s{seed}_{d}.parquet' if var == 'BASE' else f'{RC}/scores/{var}_s{seed}_{d}.parquet')
        if os.path.exists(f): out.append(pd.read_parquet(f).assign(tday=d))
    return pd.concat(out, ignore_index=True) if out else None
G = load_g(); rows, legs = [], []
for s in SEEDS:
    S = load('BASE', s); base = sim(picks_rule(S, G))
    V = {'BASE': base, 'BASE@25': sim(picks_rule(S, G, fixed=0.025))}
    for v in VARS:
        SV = load(v, s)
        if SV is None or SV.tday.nunique() < len(DAYS):
            print(f'{v} seed {s}: {0 if SV is None else SV.tday.nunique()}/{len(DAYS)} days, skipped'); continue
        V[v] = sim(picks_rule(SV, G)); V[f'{v}@25'] = sim(picks_rule(SV, G, fixed=0.025))
    for v, Y in V.items():
        legs.append(Y[['mint', 'tday', 'ts', 'ret', 'size', 'sol', 'rug', 'tp', 'broad', 's', 'cut']].assign(var=v, seed=s))
        for per in PER: rows.append(dict(var=v, seed=s, per=per, **stats(Y, per, base)))
Gr = pd.DataFrame(rows); Gr.to_csv(f'{R}/runs_{TAG}.csv', index=False); pd.concat(legs).to_parquet(f'{R}/legs_{TAG}.parquet')
W = Gr.pivot_table(index=['var', 'seed'], columns='per', values=['sol_day', 'dd', 'sol'])
b = W.xs('BASE', level='var'); out = []
for v in Gr['var'].unique():
    w = W.xs(v, level='var'); bb = b.loc[w.index]
    better = ((w['dd']['TUNE'] > bb['dd']['TUNE'] + 1e-9) & (w['dd']['TEST'] > bb['dd']['TEST'] + 1e-9) &
              (w['sol']['TUNE'] + w['sol']['TEST'] >= 0.9 * (bb['sol']['TUNE'] + bb['sol']['TEST'])))
    out.append(dict(var=v, ddTT_worst=min(w['dd']['TUNE'].min(), w['dd']['TEST'].min()),
                    prof_TT=100 * (w['sol']['TUNE'] + w['sol']['TEST']).sum() / (bb['sol']['TUNE'] + bb['sol']['TEST']).sum(),
                    pass_seeds=int(better.sum()), n_seeds=len(w),
                    **{f'{p}_{k}': (w['sol_day'][p].mean() if k == 'day' else w['dd'][p].mean() if k == 'dd' else w['dd'][p].min())
                       for p in PER for k in ('day', 'dd', 'ddw')}))
O = pd.DataFrame(out).sort_values(['ddTT_worst', 'prof_TT'], ascending=[False, False]); O.round(3).to_csv(f'{R}/rank_{TAG}.csv', index=False)
M = Gr.groupby(['var', 'per'])[['sol_day', 'dd', 'buys_day', 'rug', 'fac_share', 'tp', 'good_gained', 'new_buys', 'gone_buys']].mean()
pd.set_option('display.width', 280); pd.set_option('display.max_rows', 500); pd.set_option('display.max_columns', 50)
with open(f'{R}/report_{TAG}.txt', 'w') as f:
    f.write(f'seeds {SEEDS}\nRANK (TUNE+TEST worst-seed DD, then profit; pass = better DD TUNE and TEST at >= 90% TUNE+TEST profit)\n')
    f.write(O.round(3).to_string(index=False) + '\n\nPER PERIOD (mean of seeds)\n' + M.round(3).to_string() + '\n')
print(open(f'{R}/report_{TAG}.txt').read())
