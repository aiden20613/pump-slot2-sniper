import pandas as pd
O = '/root/.hermes/cache/scratch/namecap'
print(open('/root/aiden-bot/research/namecap/eval.log').read()[:1500])
G = pd.read_csv(f'{O}/grid.csv')
c = ['variant', 'TEST_sol_day', 'TEST_dd', 'TEST_dd_worst_seed', 'TEST_worst_day', 'TEST_buys_day', 'TEST_rug_share', 'TEST_removed_share',
     'TEST_removed_sol_day', 'TEST_removed_rug_share', 'TEST_removed_mean_pct', 'TEST_resized_delta_day', 'TEST_dd_seeds_better', 'TUNE_sol_day', 'TUNE_dd',
     'TUNE_dd_worst_seed', 'TUNE_worst_day', 'TUNE_buys_day', 'TUNE_rug_share', 'TUNE_removed_share', 'TUNE_removed_sol_day', 'TUNE_removed_mean_pct',
     'TUNE_resized_delta_day', 'TUNE_dd_seeds_better']
pd.set_option('display.width', 400); pd.set_option('display.max_columns', 40)
print(G[c].round(3).to_string())
print(G.sort_values(['TUNE_dd', 'TUNE_sol_day'], ascending=False)[['variant', 'TUNE_dd', 'TUNE_sol_day', 'TEST_dd', 'TEST_sol_day']].round(3).head(12).to_string())
R = pd.read_csv(f'{O}/grid_runs.csv')
print(R[R.period == 'TEST'].pivot(index='variant', columns='seed', values='dd').round(3).to_string())
