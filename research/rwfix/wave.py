"""4 Dec 11:00-12:45 UTC waves (Warren Currency, Claude | Official, Quantum Inu, Pois/Prian, FIGHT): per variant (seed 1 = live
model's seed, and mean of seeds) buys, SOL, rugs, wave buys, what was bought instead; and how many wave launches each gate blocks.
usage: wave.py TAG [VAR,VAR,...]  -> wave_<TAG>.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import *
R = '/root/aiden-bot/research/rwfix'
TAG = sys.argv[1]; VARS = sys.argv[2].split(',') if len(sys.argv) > 2 else None
a, b = 1796342400 + 11 * 3600, 1796342400 + 12.75 * 3600
G = load_g(); W = G[(G.ts >= a) & (G.ts < b)]
def is_wave(k_nm, k_sy):
    return (k_nm.isin(['warrencurrency', 'claudeofficial', 'quantuminu', 'fight']) | k_nm.str.contains('pois') | k_sy.isin(['pois', 'prian']))
wv = is_wave(W.k_nm, W.k_sy); WV = W[wv]
print(f'wave launches 11:00-12:45: {len(WV)} ({WV.k_nm.value_counts().to_dict()}), rugs {(WV.ret < -0.4).sum()}')
L = pd.read_parquet(f'{R}/legs_{TAG}.parquet'); L = L[(L.ts >= a) & (L.ts < b)].copy()
L['name'] = L.mint.map(G.k_nm); L['wave'] = L.mint.isin(WV.index)
rows = []
for (v, s), g in L.groupby(['var', 'seed']):
    if VARS and v not in VARS: continue
    B = L[(L['var'] == 'BASE') & (L.seed == s)]
    add = g[~g.mint.isin(B.mint)]; gone = B[~B.mint.isin(g.mint)]
    rows.append(dict(var=v, seed=s, buys=len(g), sol=g.sol.sum(), rugs=int(g.rug.sum()), wave_buys=int(g.wave.sum()), wave_sol=g[g.wave].sol.sum(),
                     wave_rugs=int(g[g.wave].rug.sum()), skipped=len(gone), skipped_sol=gone.sol.sum(), added=len(add), added_sol=add.sol.sum(),
                     added_tp=int(add.tp.sum()), added_rugs=int(add.rug.sum())))
O = pd.DataFrame(rows); O.round(3).to_csv(f'{R}/wave_{TAG}.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
print('SEED 1'); print(O[O.seed == 1].sort_values('sol', ascending=False).round(3).to_string(index=False))
if O.seed.nunique() > 1:
    print('MEAN OF SEEDS'); print(O.groupby('var').mean(numeric_only=True).drop(columns='seed').sort_values('sol', ascending=False).round(3).to_string())
B1 = L[(L['var'] == 'BASE') & (L.seed == 1)]
print('BASE seed-1 picks by name:'); print(B1.groupby('name').agg(n=('sol', 'size'), sol=('sol', 'sum'), rugs=('rug', 'sum')).sort_values('n', ascending=False).head(12).round(3).to_string())
# per wave name, seed 1 and mean of seeds: buys / SOL / rugs
L['wname'] = np.where(L.wave, L.mint.map(G.k_nm).fillna('?'), '')
L.loc[L.wave & L.wname.str.contains('pois'), 'wname'] = 'pois'
Wn = L[L.wave].groupby(['var', 'seed', 'wname']).agg(n=('sol', 'size'), sol=('sol', 'sum'), rugs=('rug', 'sum')).reset_index()
Wn.to_csv(f'{R}/wave_names_{TAG}.csv', index=False)
print('WAVE BUYS BY NAME (mean of seeds; n buys / SOL)')
print(Wn.groupby(['var', 'wname'])[['n', 'sol', 'rugs']].sum().div(L.seed.nunique()).unstack('wname').round(3).to_string())
