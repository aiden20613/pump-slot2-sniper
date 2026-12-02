import pandas as pd, numpy as np
P = '/root/.hermes/cache/scratch/protect'; O = '/root/aiden-bot/research/protect'
X = pd.read_pickle(f'{P}/res.pkl'); res = X['res']; W = X['W']
def dd(x):
    c = np.cumsum(x); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min())
K = [('LIVE actual', 'ACTUAL (live, no change)'), ('A1 rug veto 0.3', 'A1 rug veto P>=0.3'), ('A2 det >=0.3 s1', 'A2 factory detector >=0.3 (s1)'),
     ('A2 det >=0.1 s1', 'A2 factory detector >=0.1 (s1)'), ('Twitter reused: skip', 'B2 twitter reused (any) 24h | skip only (causal)'),
     ('Twitter reused: skip/sell', 'B2 twitter reused (any) 24h | skip, else sell on arrival'),
     ('Funding: sell after buy', 'B3 funded <= 5 s before, >= 5 SOL | skip, else sell on arrival'),
     ('Image reused 6h: skip', 'B1 image reused (any launch) 6h | skip only (causal)'),
     ('Link used by a rug: skip', 'B2 any link reused by a rug | skip only (causal)')]
L = ['method                     ' + '  '.join(f'{d[5:]:>13s}' for d in sorted(W.day.unique())) + '   (net / max DD per day)']
for lab, k in K:
    net = res[k][0]; cells = []
    for d in sorted(W.day.unique()):
        m = (W.day == d).to_numpy(); cells.append(f'{net[m].sum():+.2f}/{dd(net[m]):+.2f}')
    L.append(f'{lab:26s} ' + '  '.join(f'{c:>13s}' for c in cells))
txt = '\n'.join(L); print(txt); open(f'{O}/per_day_best.txt', 'w').write(txt + '\n')
