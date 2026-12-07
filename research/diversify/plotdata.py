"""Data for the chart: cumulative SOL (mean of seeds) for V1F FIX alone, the best 2 pairs and those candidates alone,
at the sizes chosen in report.py (choice_<TAG>.csv). env TAG, PICK=cand1,cand2 -> curves_plot_<TAG>.parquet"""
import os, numpy as np, pandas as pd
os.environ.setdefault('SEEDS', '1,2,3,4')
import eval as E
TAG = os.environ.get('TAG', 'final'); DV = E.DV
C = pd.read_csv(f'{DV}/choice_{TAG}.csv'); C = C[C.main == 'FIX'].set_index('cand')
PICK = os.environ['PICK'].split(',')
out = []
for k in E.SEEDS:
    Yv, Fv = E.main_picks(k, 'FIX'); A = E.capped(Yv, Yv['size'].to_numpy())
    out.append(pd.DataFrame({'ts': A.ts, 'sol': E.book(A), 'line': 'V1F alone', 'seed': k}))
    for c in PICK:
        sb = float(C.loc[c, 'size']); B0 = E.capped(E.cand_picks(c, k, Fv), sb)
        a, b, _, _ = E.pair(A, B0, sb)
        out.append(pd.DataFrame({'ts': b.ts, 'sol': b.sol, 'line': f'{c} alone', 'seed': k}))
        out.append(pd.DataFrame({'ts': np.r_[a.ts, b.ts], 'sol': np.r_[a.sol, b.sol], 'line': f'V1F + {c}', 'seed': k}))
pd.concat([o.reset_index(drop=True) for o in out], ignore_index=True).to_parquet(f'{DV}/curves_plot_{TAG}.parquet'); print('ok')
