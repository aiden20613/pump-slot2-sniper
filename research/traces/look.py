"""Per-day SOL (4-seed mean) for key options, trace-group gain share in A, and one example coin (F1 bought, A skipped / vetoed)."""
import glob, json, numpy as np, pandas as pd, sys
sys.path.insert(0, '/root/aiden-bot/research/traces')
from wf import S, GROUPS
O = '/root/aiden-bot/research/traces'; RW = '/root/aiden-bot/research/rugwave/scores'
D = pd.read_csv(f'{O}/daily.csv', index_col=0, header=[0, 1])
keys = ['F1 (live)', 'A live edges', 'F1 + rug VETO 0.3', 'F1 + rug VETO 0.2', 'A + rug VETO 0.3']
M = pd.DataFrame({k: D[k].mean(axis=1) for k in keys if k in D.columns.get_level_values(0)})
print(M.loc['2026-11-13':].round(2).to_string())
I = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/imp/A_s*_*.parquet')])
g = I.groupby('feat').gain.mean()
grp = {f: k for k, v in GROUPS.items() for f in v}
print('gain share by group (A, mean over seeds/days):', {k: round(float(g[[f for f in v if f in g]].sum()) * 100, 1) for k, v in GROUPS.items()},
      'F1 inputs', round(float(g[[f for f in g.index if f not in grp]].sum()) * 100, 1))
print('top traces:', (g[[f for f in g.index if f in grp]].sort_values(ascending=False).head(8) * 100).round(2).to_dict())
# example: TEST/NEW coin, F1 seed 1 bought (rug), A seed 1 did not, show values
L = pd.concat([pd.read_parquet(f, columns=['mint', 'name', 'ts', 'ret', 'secs', 's_rsr_sol', 'dev_sol', 'n_buyers01', 'k_full_crash6h']) for f in
               sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-11-2*.parquet'))]).drop_duplicates('mint').set_index('mint')
TRc = pd.read_parquet(f'{S}/traces.parquet').set_index('mint')
rows = []
for d in ['2026-11-26', '2026-11-27']:
    f1 = pd.read_parquet(f'{S}/scores/F1_s1_{d}.parquet').set_index('mint'); a = pd.read_parquet(f'{S}/scores/A_s1_{d}.parquet').set_index('mint')
    rc = pd.read_parquet(f'{S}/rc/F1_rcT_s1.parquet').set_index('mint').p
    j = f1.join(a, rsuffix='_A').join(L).join(rc)
    j = j[(j.s >= j.cut) & (j.s_A < j.cut_A) & (j.ret < -0.4)]
    rows.append(j)
J = pd.concat(rows).sort_values('s', ascending=False)
J = J.join(TRc[['c_multi_te_share', 'c_no_xfer_create', 'c_w_prev_rugshare', 'c_fee_sol', 'c_b01_round', 'c_max_te_tx', 'c_creator_left_sol']])
pd.set_option('display.width', 250)
print(len(J), 'F1-bought rugs that A skipped (seed 1, 26-27 Nov)')
print(J[['name', 'ts', 's', 'cut', 's_A', 'cut_A', 'p', 'ret', 'secs', 's_rsr_sol', 'dev_sol', 'n_buyers01', 'c_multi_te_share', 'c_no_xfer_create',
         'c_w_prev_rugshare', 'c_b01_round', 'c_max_te_tx']].head(8).round(4).to_string())
# also: winners A skipped
