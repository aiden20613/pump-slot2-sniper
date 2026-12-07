"""4 Dec 11:00-12:45 UTC waves per variant: buys, SOL, rugs, wave buys/SOL, spec-leg buys. usage: wave.py TAG VAR,VAR,... -> wave_<TAG>.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import load_g
R2 = '/root/aiden-bot/research/facspec'
TAG = sys.argv[1]; VARS = sys.argv[2].split(',')
a, b = 1796342400 + 11 * 3600, 1796342400 + 12.75 * 3600
G = load_g(); W = G[(G.ts >= a) & (G.ts < b)]
wv = W.k_nm.isin(['warrencurrency', 'claudeofficial', 'quantuminu', 'fight']) | W.k_nm.str.contains('pois') | W.k_sy.isin(['pois', 'prian'])
WV = W[wv]
L = pd.read_parquet(f'{R2}/legs_{TAG}.parquet'); L = L[(L.ts >= a) & (L.ts < b) & L['var'].isin(VARS)].copy()
L['wave'] = L.mint.isin(WV.index); L['name'] = L.mint.map(G.k_nm)
rows = []
for (v, s), g in L.groupby(['var', 'seed']):
    w = g[g.wave]
    rows.append(dict(var=v, seed=s, buys=len(g), sol=g.sol.sum(), rugs=int(g.rug.sum()), wave_buys=len(w), wave_sol=w.sol.sum(),
                     wave_rugs=int(w.rug.sum()), wave_tp=int(w.tp.sum()), spec_buys=int((g.leg == 'spec').sum()), spec_sol=g[g.leg == 'spec'].sol.sum(),
                     by_name='; '.join(f'{n} {len(x)}/{x.sol.sum():+.3f}' for n, x in w.groupby('name'))))
O = pd.DataFrame(rows); O.round(3).to_csv(f'{R2}/wave_{TAG}.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 120)
print(f'wave launches {len(WV)}, rugs {(WV.ret < -0.4).sum()}, TP {(WV.ret >= 0.28).sum()}')
print(O[O.seed == 1].sort_values('sol', ascending=False).round(3).to_string(index=False))
if O.seed.nunique() > 1: print(O.groupby('var').mean(numeric_only=True).drop(columns='seed').sort_values('sol', ascending=False).round(3).to_string())
