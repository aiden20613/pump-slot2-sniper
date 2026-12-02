import pandas as pd, numpy as np
P = '/root/.hermes/cache/scratch/protect'; O = '/root/aiden-bot/research/protect'
X = pd.read_pickle(f'{P}/res.pkl'); res = X['res']; W = X['W']
T = pd.read_parquet(f'{P}/T_eval.parquet').set_index('id')
W['type'] = T.type.reindex(W.id).to_numpy()
print(W[W.frug].groupby('day').type.value_counts().unstack().fillna(0))
codes = {'A1': 'A1 rug veto P>=0.3', 'A2': 'A2 factory detector >=0.3 (s1)', 'A2.1': 'A2 factory detector >=0.1 (s1)',
         'TW': 'B2 twitter reused (any) 24h | skip only (causal)', 'TWs': 'B2 twitter reused (any) 24h | skip, else sell on arrival',
         'FUN': 'B3 funded <= 5 s before, >= 5 SOL | skip, else sell on arrival', 'IMG': 'B1 image reused (any launch) 6h | skip only (causal)'}
frug = W.frug.to_numpy(bool)
rows = []
for key, g in W.groupby('key'):
    if not g.frug.any(): continue
    idx = g.index.to_numpy()
    d = dict(name=g.name.iloc[0][:22], buys=len(g), rugs=int(g.rug.sum()), fac=int(g.frug.sum()), net=round(g.net.sum(), 3))
    for c, k in codes.items():
        net, act = res[k]; d[c] = int(((act[idx] > 0) & frug[idx]).sum())
    rows.append(d)
N = pd.DataFrame(rows).sort_values(['fac', 'net'], ascending=[False, True])
print(N.head(25).to_string(index=False)); print('names with a factory rug', len(N), 'factory rugs', N.fac.sum())
tot = {c: N[c].sum() for c in codes}; print('caught totals', tot)
N.to_csv(f'{O}/names.csv', index=False)
