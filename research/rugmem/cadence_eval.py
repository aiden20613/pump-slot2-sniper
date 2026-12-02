# Evaluate the retraining-cadence runs (scores_cad/K{K}_s{seed}_{T}.parquet): plain F1, 0.05 SOL per buy.
import glob, re, datetime as dt, pandas as pd, numpy as np
from zoneinfo import ZoneInfo
R = '/root/aiden-bot/research/rugmem'
ET = ZoneInfo('America/New_York')
rows = []
for f in glob.glob(f'{R}/scores_cad/K*_s*_*.parquet'):
    K, s, T = map(int, re.findall(r'K(\d+)_s(\d+)_(\d+)', f)[0])
    d = pd.read_parquet(f); d = d[d.s >= d.cut]
    d['K'] = K; d['seed'] = s; rows.append(d)
P = pd.concat(rows); P['sol'] = 0.05 * (P.ret + 0.006) - 0.0006
P = P.sort_values('ts')
T_RECENT = dt.datetime(2026, 11, 16, 19, 0, tzinfo=ET).timestamp()     # Nov 17 00:00 UTC
T_1H = dt.datetime(2026, 11, 16, 19, 0, tzinfo=ET).timestamp()
T_TODAY = dt.datetime(2026, 11, 23, 0, 0, tzinfo=ET).timestamp(); T_DROP = dt.datetime(2026, 11, 23, 14, 27, tzinfo=ET).timestamp()
def st(x, days=None):
    if not len(x): return (0, 0.0, 0.0)
    c = x.sol.cumsum(); return (len(x), x.sol.sum() / (days or 1), (c - c.cummax()).min())
out = []
for (K, s), d in P.groupby(['K', 'seed']):
    full = d if K != 1 else d.iloc[0:0]
    span = (d.ts.max() - d.ts.min()) / 86400
    a = st(d[d.ts >= T_1H], (d.ts.max() - T_1H) / 86400)          # common window for all K incl 1 h
    b = st(full, span) if K != 1 else (np.nan, np.nan, np.nan)
    t = st(d[d.ts >= T_TODAY]); dr = st(d[d.ts >= T_DROP])
    out.append(dict(K=K, seed=s, all_sol_day=b[1], all_dd=b[2], nov17_sol_day=a[1], nov17_dd=a[2], today_sol=t[1], today_dd=t[2], drop_sol=dr[1], buys_day=b[0] / span if K != 1 else a[0] / ((d.ts.max() - T_1H) / 86400)))
O = pd.DataFrame(out)
pd.set_option('display.width', 220)
print(O.round(3).to_string(index=False))
print('\nmean over seeds:')
print(O.groupby('K').mean(numeric_only=True).drop(columns='seed').round(3).to_string())
