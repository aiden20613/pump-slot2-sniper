import pandas as pd
G = pd.read_csv('/root/aiden-bot/research/exits/grid_runs.csv')
x = G[(G.fill == 'slot') & (G.name == 'TP+30 SL-20 120s')]
print(x.groupby(['period', 'cap', 'seed'])[['sol_day', 'dd', 'n']].mean().round(3).to_string())
