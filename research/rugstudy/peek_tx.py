import pandas as pd
S = '/root/.hermes/cache/scratch/rugstudy'
T = pd.read_parquet(f'{S}/trades.parquet'); D = pd.read_parquet(f'{S}/feat_relay2.parquet').set_index('mint')
for m in ['GKNhsVpGfP5Rj1KdPakR8x6ZUFE6XxKziunP8NEypump', '7KmVE1nHwiLTo1E5ekXSaF4yHv2yVoJFXVrzvahapump']:
    r = D.loc[m]; g = T[(T.mint == m) & (T.rel <= 1)]
    print(m, 'creator', r.creator[:6], 'csig', r.csig[:8], 'x_n_buys_create', r.x_n_buys_create, 'sol_create_others', r.x_sol_create_others)
    for s, h in g.groupby('sig', sort=False):
        print('  ', s[:8], 'rel', h.rel.iloc[0], 'n_te', h.n_te.iloc[0], 'outer', str(h.outer.iloc[0])[:6], [(u[:5], round(x, 3), int(b)) for u, x, b in zip(h.user, h.sol, h.is_buy)])
B = D[D.s_rsr_sol >= 8].copy()
B['create_share'] = B.x_sol_create_others / B.c_buy_sol_others01.clip(lower=1e-9)
print(B.groupby(pd.cut(B.create_share, [-0.01, 0.01, 0.5, 0.9, 1.01]), observed=True).rug.agg(['size', 'mean']).round(3))
P = D[D.top2].copy(); P['create_share'] = P.x_sol_create_others / P.c_buy_sol_others01.clip(lower=1e-9)
print(P.groupby(pd.cut(P.create_share, [-0.01, 0.01, 0.5, 0.9, 1.01]), observed=True).agg(n=('rug', 'size'), rug=('rug', 'mean'), ret=('ret', 'mean')).round(3))
