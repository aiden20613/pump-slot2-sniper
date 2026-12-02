import pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/rugmodel'
W = pd.read_csv(f'{S}/grid.csv')
for p in ('TUNE', 'TUNE2-16', 'TEST'): W[f'{p}_ratio'] = W[f'{p}_sol_day'] / -W[f'{p}_dd']
b = W[W.option == 'base'].iloc[0]
fam = lambda o: 'veto' if 'VETO' in o else ('size-down' if ('HALF' in o or 'NODBL' in o) else 'rule')
W['family'] = W.option.map(fam)
c = ['option', 'TEST_seeds', 'TEST_sol_day', 'TEST_dd', 'TEST_dd_worst_seed', 'TEST_worst_day', 'TEST_buys_day', 'TEST_rug_share',
     'TEST_removed_day', 'TEST_removed_net_day', 'TEST_resized_delta_day', 'TEST_dd_seeds_better',
     'TUNE_sol_day', 'TUNE_dd', 'TUNE2-16_sol_day', 'TUNE2-16_dd', 'TUNE2-16_dd_worst_seed', 'TUNE2-16_ratio', 'TUNE2-16_dd_seeds_better',
     'TEST17-25_sol_day', 'TEST17-25_dd']
pd.set_option('display.width', 400); pd.set_option('display.max_colwidth', 32); pd.set_option('display.max_rows', 400)
print('base:'); print(W[W.option == 'base'][c].round(3).to_string())
print('\n== TUNE 2-16 Nov choice: TUNE2-16 sol/day >= 90% of base, sorted by TUNE2-16 DD then ratio ==')
sel = W[(W['TUNE2-16_sol_day'] >= 0.9 * b['TUNE2-16_sol_day'])]
print(sel.sort_values(['TUNE2-16_dd', 'TUNE2-16_ratio'], ascending=False)[c].head(20).round(3).to_string())
print('\n== by TUNE2-16 ratio (sol/|DD|) top 20 ==')
print(W.sort_values('TUNE2-16_ratio', ascending=False)[c].head(20).round(3).to_string())
for f in ('veto', 'size-down'):
    print(f'\n== {f}: sorted by TEST DD, top 30 ==')
    print(W[W.family == f].sort_values(['TEST_dd', 'TEST_sol_day'], ascending=False)[c].head(30).round(3).to_string())
print('\n== rules =='); print(W[W.family == 'rule'][c].round(3).to_string())
W[c + ['family']].to_csv(f'{S}/grid_show.csv', index=False)
