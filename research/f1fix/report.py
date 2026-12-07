"""Summary from runs_<TAG>.csv: per period x variant mean/worst over seeds, seeds with better DD than V0 (same seed), profit vs V0."""
import sys, pandas as pd, numpy as np
TAG = sys.argv[1]
G = pd.read_csv(f'/root/aiden-bot/research/f1fix/runs_{TAG}.csv')
out = []
for per, P in G.groupby('per', sort=False):
    b = P[P['var'] == 'V0'].set_index('seed')
    rows = []
    for v, Q in P.groupby('var'):
        Q = Q.set_index('seed'); s = Q.index.intersection(b.index)
        rows.append(dict(var=v, seeds=len(Q), sol_day=Q.sol_day.mean(), dd_mean=Q.dd.mean(), dd_worst=Q.dd.min(),
                         better_dd=f"{int((Q.dd[s] > b.dd[s]).sum())}/{len(s)}", profit_vs_V0=100 * Q.sol_day[s].mean() / b.sol_day[s].mean() if b.sol_day[s].mean() > 0 else np.nan,
                         buys_day=Q.buys_day.mean(), rug=Q.rug.mean(), rug_2x=Q.top_rug.mean(), pct_buy=Q.pct_buy.mean()))
    T = pd.DataFrame(rows).sort_values(['dd_mean', 'sol_day'], ascending=[False, False])
    out.append(f'== {per}\n' + T.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
txt = '\n'.join(out); open(f'/root/aiden-bot/research/f1fix/report_{TAG}.txt', 'w').write(txt + '\n'); print(txt)
