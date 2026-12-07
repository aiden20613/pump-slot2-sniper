"""Stage 3/4: variants vs BASE (V1F live rule), per seed.  env SEEDS=1  TAG=s1  GATES=DP30,DP20,...  (gate names use '+' for OR)
 BASE            V1F retrained nightly on all launches, line = q98 of yesterday's scores over ALL launches (live rule)
 FIX25           same model, fixed line 0.025 (no gate) - reference
 FILT_<g>        old model + old line, gated coins skipped
 RECUT_<g>       old model, line = q98 of yesterday's CLEAN launches, gated coins never bought
 CLEAN_<g>       model retrained on CLEAN launches only (C_<g>), line = q98 of yesterday's clean launches (Aiden's idea)
 CFIX_<g>        clean model, fixed line 0.025 on clean coins
 AFIX_<g>        old model, fixed line 0.025, gated skipped
Live rule sim: tiers 0.5/1/1/1/2 x 0.0425 by margin over the line (edges 0.0065/0.0155/0.0292/0.0549), max 5 open
(slot freed at ts + 0.5 + secs), P&L = size*(ret+0.006)-0.0006.
-> runs_<TAG>.csv, legs_<TAG>.parquet, rank_<TAG>.csv, report_<TAG>.txt"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import *
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]; TAG = os.environ.get('TAG', 's1')
GATES = os.environ.get('GATES', 'DP30,DP20,DP20+MB50+TRAPT,DP20+MB50+TRAPT+OVR1h3+NM6h10').split(',')
G = load_g()
rows, legs = [], []
for s in SEEDS:
    S = load_scores('ALL', s)
    if S is None or S.tday.nunique() < len(DAYS): print('missing ALL seed', s, S.tday.nunique() if S is not None else 0); continue
    base = sim(picks_rule(S, G)); V = {'BASE': base, 'FIX25': sim(picks_rule(S, G, fixed=0.025))}
    for g in GATES:
        gm = gate(G, g.replace('+', '|'))
        V[f'FILT_{g}'] = sim(picks_rule(S, G, gm, line='old'))
        V[f'RECUT_{g}'] = sim(picks_rule(S, G, gm))
        V[f'AFIX_{g}'] = sim(picks_rule(S, G, gm, fixed=0.025))
        SC = load_scores(f'C_{g}', s)
        if SC is not None and SC.tday.nunique() == len(DAYS):
            V[f'CLEAN_{g}'] = sim(picks_rule(SC, G, gm)); V[f'CFIX_{g}'] = sim(picks_rule(SC, G, gm, fixed=0.025))
        elif SC is not None: print(f'C_{g} seed {s}: only {SC.tday.nunique()} days, skipped')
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
    out.append(dict(var=v, ddTT_worst=min(w['dd']['TUNE'].min(), w['dd']['TEST'].min()), prof_TT=100 * (w['sol']['TUNE'] + w['sol']['TEST']).sum() / (bb['sol']['TUNE'] + bb['sol']['TEST']).sum(),
                    pass_seeds=int(better.sum()), n_seeds=len(w),
                    **{f'{p}_{k}': (w['sol_day'][p].mean() if k == 'day' else w['dd'][p].mean() if k == 'dd' else w['dd'][p].min())
                       for p in PER for k in ('day', 'dd', 'ddw')}))
O = pd.DataFrame(out).sort_values(['ddTT_worst', 'prof_TT'], ascending=[False, False]); O.round(3).to_csv(f'{R}/rank_{TAG}.csv', index=False)
M = Gr.groupby(['var', 'per'])[['sol_day', 'dd', 'buys_day', 'rug', 'fac_share', 'tp', 'good_gained', 'fac_blocked', 'new_buys', 'gone_buys']].mean()
pd.set_option('display.width', 260); pd.set_option('display.max_rows', 500)
with open(f'{R}/report_{TAG}.txt', 'w') as f:
    f.write(f'seeds {SEEDS}\nRANK (TUNE+TEST worst-seed DD, then profit; pass = better DD TUNE and TEST at >= 90% TUNE+TEST profit)\n')
    f.write(O.round(3).to_string(index=False) + '\n\nPER PERIOD (mean of seeds)\n' + M.round(3).to_string() + '\n')
print(open(f'{R}/report_{TAG}.txt').read())
