"""Gate selection on seed 1 (TUNE decides; other periods shown for information only).
For every sign/threshold: FILT (old model + old q98 line over all launches, gated coins skipped) and RECUT (old model, line =
q98 of yesterday's CLEAN launches, gated coins never bought). Live rule sim (tiers, max 5 open).
Then OR-combos of the TUNE-best threshold per family. -> select_s1.csv"""
import itertools, numpy as np, pandas as pd, sys
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import *
G = load_g(); S = load_scores('ALL', 1)
base = sim(picks_rule(S, G))
def run(rule, mode):
    gm = gate(G, rule)
    Y = sim(picks_rule(S, G, gm, line='old' if mode == 'FILT' else 'q98'))
    return Y
rows = []
def add(rule, mode, Y):
    d = dict(rule=rule, mode=mode)
    for per in PER:
        st = stats(Y, per, base)
        for k in ('sol_day', 'dd', 'buys_day', 'rug', 'fac_share'): d[f'{per}_{k}'] = st[k]
    rows.append(d)
add('BASE', '-', base)
for s in SIGNS:
    for mode in ('FILT', 'RECUT'): add(s, mode, run(s, mode))
O = pd.DataFrame(rows)
b = O.iloc[0]
O['tune_prof'] = 100 * O.TUNE_sol_day / b.TUNE_sol_day; O['tune_ddgain'] = O.TUNE_dd - b.TUNE_dd
# TUNE-best per family and mode: best TUNE DD with >= 90% TUNE profit
O['fam'] = O.rule.map(lambda r: FAMILY.get(next((k for k in sorted(FAMILY, key=len, reverse=True) if r.startswith(k)), ''), ''))
best = {}
for (fam, mode), g in O[(O.rule != 'BASE') & (O.tune_prof >= 90)].groupby(['fam', 'mode']):
    g = g.sort_values(['TUNE_dd', 'TUNE_sol_day'], ascending=False)
    if g.TUNE_dd.iloc[0] > b.TUNE_dd: best[(fam, mode)] = g.rule.iloc[0]
print('TUNE-best per family:', best, flush=True)
for mode in ('FILT', 'RECUT'):
    cand = [r for (f, m), r in best.items() if m == mode]
    for n in (2, 3, 4):
        for c in itertools.combinations(cand, n):
            rule = '|'.join(c); add(rule, mode, run(rule, mode))
O = pd.DataFrame(rows); b = O.iloc[0]
O['tune_prof'] = 100 * O.TUNE_sol_day / b.TUNE_sol_day; O['tune_ddgain'] = O.TUNE_dd - b.TUNE_dd
O['test_prof'] = 100 * O.TEST_sol_day / b.TEST_sol_day
O.round(3).to_csv(f'{R}/select_s1.csv', index=False)
pd.set_option('display.width', 300); pd.set_option('display.max_rows', 400)
cols = ['rule', 'mode', 'TUNE_sol_day', 'TUNE_dd', 'tune_prof', 'TEST_sol_day', 'TEST_dd', 'test_prof', 'NEW_sol_day', 'NEW_dd', 'D2-4_sol_day', 'D2-4_dd', 'TUNE_buys_day', 'TUNE_rug', 'TUNE_fac_share']
print(O[cols].sort_values(['TUNE_dd'], ascending=False).round(3).to_string(index=False))
