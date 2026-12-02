"""--scope all (shared history) vs the live pipeline over 2026-10-09..11-24: SOL rows matched by mint (first copies):
slot-0/1 inputs and outcomes must be equal; history inputs: share of rows equal per input and rows with all 81 equal."""
import glob, json, os
import numpy as np, pandas as pd
R = '/root/aiden-bot/research/nonsol-live'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
S01 = ['hour', 'full_tx', 'cu_price', 'tip_lamports', 'alt', 's_trades', 's_rsr_sol', 'dev_sol', 's_buy_sol', 's_sell_sol',
       'creator_sold_by_s1', 'n_buyers01', 'n_buyers0', 'max_buy', 'name_len', 'sym_upper']
OUT = ['ret', 'why', 'secs', 'gap', 'hole', 'n_trades']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
T = pd.read_parquet(f'{R}/table.parquet', columns=['mint', 'nonsol', 'recreated'] + FP + OUT + FAST)
T = T[~T.nonsol & ~T.recreated].set_index('mint')
P = pd.concat([pd.read_parquet(f, columns=['mint'] + FP + OUT) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
               if os.path.basename(f)[:10] <= '2026-11-24'], ignore_index=True)
P = P[~P.mint.duplicated()].set_index('mint')
X = pd.read_parquet(f'{R}/sol_fast.parquet'); X = X[~X.recreated].set_index('mint')[FAST]
P = P.join(X)
com = P.index.intersection(T.index)
lines = [f'pipeline SOL rows {len(P)}, --scope all SOL rows {len(T)}, common {len(com)}']
def eq(c):
    a, b = P.loc[com, c], T.loc[com, c]
    if a.dtype.kind in 'fi' or b.dtype.kind in 'fi':
        a = a.astype(float).to_numpy(); b = b.astype(float).to_numpy(); return (a == b) | (np.isnan(a) & np.isnan(b))
    return (a.to_numpy() == b.to_numpy())
lines.append('slot-0/1 inputs, % equal: ' + ', '.join(f'{c} {eq(c).mean()*100:.3f}' for c in S01))
lines.append('outcomes, % equal: ' + ', '.join(f'{c} {eq(c).mean()*100:.3f}' for c in OUT))
hist = [c for c in FP if c not in S01]
allq = np.ones(len(com), bool)
per = {}
for c in hist:
    e = eq(c); allq &= e; per[c] = e.mean() * 100
lines.append(f'history inputs ({len(hist)}): rows with all equal {allq.mean()*100:.2f}%; median input equal {np.median(list(per.values())):.1f}%')
lines.append('per history input % equal: ' + ', '.join(f'{c} {v:.1f}' for c, v in per.items()))
lines.append('FAST inputs (SOL-only memory vs shared memory) % equal: ' + ', '.join(f'{c} {eq(c).mean()*100:.1f}' for c in FAST))
txt = '\n'.join(lines); print(txt); open(f'{R}/val/hist_diff_all_days.txt', 'w').write(txt + '\n')
