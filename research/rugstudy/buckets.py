import pandas as pd, numpy as np, sys
S = '/root/.hermes/cache/scratch/rugstudy'
D = pd.read_parquet(f'{S}/feat_relay2.parquet'); B = D[D.s_rsr_sol >= 8]; P = D[D.top2]
def tab(pop, c, bins, name):
    t = pop.assign(b=pd.cut(pop[c], bins, include_lowest=True)).groupby('b', observed=True).agg(n=('mint', 'size'), rug=('rug', 'mean'), ret=('ret', 'mean'))
    print(name, c); print(t.round(3).to_string())
for c, bins in (('c_multi_te_share', [0, 0.01, 0.5, 0.9, 1.0]), ('c_max_te_tx', [0, 1, 2, 4, 8, 50]), ('c_b01_round', [0, 0.01, 0.3, 0.6, 1]),
                ('c_w_prev_rugshare', [0, 0.01, 0.1, 0.2, 0.4, 1]), ('x_n_xfers', [0, 0.5, 1.5, 10]), ('c_ata_first_share', [0, 0.01, 0.3, 0.6, 1]),
                ('c_creator_left_sol', [-100, 0.5, 2, 5, 15, 40, 1e5]), ('x_fee', [0, 5000, 10000, 50000, 200000, 1e9]), ('cp_n_1h', [0, 0.5, 1.5, 3.5, 10, 1e4])):
    tab(B, c, bins, 'BUSY8'); tab(P, c, bins, 'PICKS')
