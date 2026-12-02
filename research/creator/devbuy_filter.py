# Quick test: filter fp picks whose creator buys ~1 SOL of its own coin in the create tx (the factory template).
import glob, pandas as pd, numpy as np
R = pd.concat([pd.read_parquet(f, columns=['mint', 'us_buy_sol', 'us_pre', 'cr_buy_sol']) for f in sorted(glob.glob('/root/aiden-bot/research/creator/raw/*.parquet'))]).drop_duplicates('mint')
P = pd.read_parquet('/root/aiden-bot/research/rugmem/picks_all.parquet')
P = P[P.option == 'base']
P = P.merge(R, on='mint', how='left')
P['sol'] = 0.05 * (P.ret + 0.006) - 0.0006
P['rug'] = P.ret < -0.4
print('picks (4 seeds)', len(P), 'with create-tx data', P.us_buy_sol.notna().mean().round(3))
def dd(x):
    c = x.sort_values('ts').sol.cumsum(); return (c - c.cummax()).min()
rules = {
    'none': lambda d: pd.Series(False, index=d.index),
    'dev buy 0.95-1.01 SOL': lambda d: d.us_buy_sol.between(0.95, 1.01),
    'dev buy 0.90-1.05 SOL': lambda d: d.us_buy_sol.between(0.90, 1.05),
    'dev buy 0.95-1.01 & balance >= 3 SOL': lambda d: d.us_buy_sol.between(0.95, 1.01) & (d.us_pre >= 3),
    'dev buy >= 0.9 SOL (any big dev buy)': lambda d: d.us_buy_sol >= 0.9,
    'dev buy >= 2 SOL': lambda d: d.us_buy_sol >= 2,
}
days = P.day.nunique()
rows = []
for name, f in rules.items():
    for seed, d in P.groupby('seed'):
        m = f(d).fillna(False).to_numpy(bool)
        k, s = d[~m], d[m]
        rows.append(dict(rule=name, seed=seed, buys_day=len(k) / days, sol_day=k.sol.sum() / days, dd=dd(k),
                         skipped_day=len(s) / days, skipped_rug_share=s.rug.mean() if len(s) else np.nan,
                         skipped_sol_day=s.sol.sum() / days, kept_rug_share=k.rug.mean()))
T = pd.DataFrame(rows).groupby('rule', sort=False).mean(numeric_only=True).drop(columns='seed')
pd.set_option('display.width', 220)
print(f'OOS days {days} (Oct 30 - Nov 22), 0.05 SOL per buy, mean of 4 seeds')
print(T.round(3).to_string())
base_rug = P.rug.mean()
print('all picks rug share', round(base_rug, 3))
# last 6 days only
Q = P[P.day >= '2026-11-17']
for name in ('none', 'dev buy 0.95-1.01 SOL'):
    m = rules[name](Q).fillna(False).to_numpy(bool)
    print('RECENT', name, 'sol/day', round(Q[~m].sol.sum() / Q.day.nunique() / 4, 3), 'skipped rug share', round(Q[m].rug.mean(), 3) if m.any() else None, 'skipped sol/day', round(Q[m].sol.sum() / Q.day.nunique() / 4, 3))
