"""AUC of each detector on F1 picks (seed-matched), per period: target rug (<-40%), old factory, machine (old+v2), v2 only."""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/root/aiden-bot/research/fac2')
from eval2 import seed_data, PER
def auc(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, float)
    if y.sum() == 0 or (~y).sum() == 0: return np.nan
    r = pd.Series(p).rank().to_numpy(); return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
rows = []
for seed in (1, 2, 3, 4):
    Y = seed_data(seed)
    for per, (a, b) in PER.items():
        K = Y[(Y.day >= a) & (Y.day <= b)]
        for v in ('OLD', 'N1', 'N2'):
            rows.append(dict(seed=seed, per=per, var=v, rug=auc(K.ret < -.4, K['p_' + v]), oldfac=auc(K.fac, K['p_' + v]),
                             machine=auc(K.fac | K.v2, K['p_' + v]), v2=auc(K.v2, K['p_' + v]), n_v2=int(K.v2.sum())))
A = pd.DataFrame(rows); t = A.groupby(['per', 'var'])[['rug', 'oldfac', 'machine', 'v2', 'n_v2']].mean().round(3)
print('AUC on F1 picks, mean of 4 seeds (n_v2 = v2 coins among picks per seed)'); print(t.to_string())
open('/root/aiden-bot/research/fac2/auc.txt', 'w').write(t.to_string() + '\n')
