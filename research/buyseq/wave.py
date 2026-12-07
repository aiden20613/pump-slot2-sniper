"""4 Dec 11:00-12:45 UTC waves (Warren Currency, Claude | Official, Quantum Inu, Pois/Prian, FIGHT; facgate/wave.py names):
per wave launch, what BASE (V1F) and the BUYSEQ variants bought (slot, size, ret, SOL) or skipped, seed 1 + mean of seeds.
usage: wave.py TAG VAR,VAR  -> wave_<TAG>.csv (per variant/seed), wave_launches_<TAG>.csv (seed-1 per launch)"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); import fg
R = '/root/aiden-bot/research/buyseq'
TAG = sys.argv[1]; VARS = sys.argv[2].split(',')
a, b = 1796342400 + 11 * 3600, 1796342400 + 12.75 * 3600
G = fg.load_g(); W = G[(G.ts >= a) & (G.ts < b)]
wv = (W.k_nm.isin(['warrencurrency', 'claudeofficial', 'quantuminu', 'fight']) | W.k_nm.str.contains('pois') | W.k_sy.isin(['pois', 'prian']))
WV = W[wv]; rug = WV.ret < -0.4
print(f'wave launches 11:00-12:45: {len(WV)} {WV.k_nm.value_counts().to_dict()}, rugs {int(rug.sum())}, hit +30% {(WV.ret >= 0.28).sum()}')
L = pd.read_parquet(f'{R}/legs_{TAG}.parquet'); L = L[(L.ts >= a - 1) & (L.ts < b + 10)].copy()
L['wave'] = L.mint.isin(WV.index); L['name'] = L.mint.map(G.k_nm)
rows = []
for (v, s), g in L.groupby(['var', 'seed']):
    if v not in VARS: continue
    w = g[g.wave]
    rows.append(dict(var=v, seed=s, buys=len(g), sol=g.sol.sum(), rugs=int(g.rug.sum()), wave_buys=len(w), wave_sol=w.sol.sum(),
                     wave_rugs=int(w.rug.sum()), wave_tp=int(w.tp.sum()), wave_med_slot=float((w.k + 1).median()) if len(w) else np.nan,
                     other_sol=g[~g.wave].sol.sum()))
O = pd.DataFrame(rows); O.round(3).to_csv(f'{R}/wave_{TAG}.csv', index=False)
pd.set_option('display.width', 250)
print('SEED 1'); print(O[O.seed == 1].round(3).to_string(index=False))
if O.seed.nunique() > 1: print('MEAN OF SEEDS'); print(O.groupby('var').mean(numeric_only=True).drop(columns='seed').round(3).to_string())
L1 = L[(L.seed == 1) & L.wave]
P = WV[['k_nm', 'ts', 'ret']].copy(); P['t'] = pd.to_datetime(P.ts, unit='s').dt.strftime('%H:%M:%S')
for v in VARS:
    x = L1[L1['var'] == v].set_index('mint')
    P[f'{v}_slot'] = P.index.map(lambda m: int(x.k.get(m) + 1) if m in x.index else 0)
    P[f'{v}_sol'] = P.index.map(lambda m: x.sol.get(m, 0.0))
P = P.sort_values('ts'); P.round(3).to_csv(f'{R}/wave_launches_{TAG}.csv')
print('seed-1 per wave launch (slot 0 = not bought):'); print(P.drop(columns='ts').round(3).to_string())
