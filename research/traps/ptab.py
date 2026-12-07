"""Compact period table for the stage note."""
import pandas as pd, numpy as np, sys
sys.path.insert(0, '/root/aiden-bot/research/traps'); from common import per_of
R = '/root/aiden-bot/research/traps'
A = pd.read_csv(f'{R}/prev_daily.csv'); A['per'] = A.day.map(per_of)
Q = pd.read_csv(f'{R}/prev_period.csv')
defs = [c[4:] for c in A.columns if c.startswith('all_')]
for k in defs:
    print(f'\n== trap = {k}')
    print('period   %launches  %picks |  picks WITH trap: buys  %/buy  rug% |  WITHOUT: buys  %/buy  rug%')
    for per in ('TUNE', 'TEST', 'NEW', 'D2-4'):
        a = A[A.per == per]; w = (a[f'all_{k}'] * a.launches).sum() / a.launches.sum()
        p = (a[f'pick_{k}'] * a.picks).sum() / a.picks.sum()
        q = Q[(Q.defn == k) & (Q.per == per)].groupby('trap').agg(buys=('buys', 'mean'), pct=('pct', 'mean'), rug=('rug', 'mean'))
        t = q.loc[True] if True in q.index else pd.Series(dict(buys=0, pct=np.nan, rug=np.nan)); f = q.loc[False]
        print(f'{per:6s}  {w:8.1f}  {p:7.1f} |  {t.buys:20.0f}  {t.pct:+5.1f}  {t.rug:4.0f} |  {f.buys:13.0f}  {f.pct:+5.1f}  {f.rug:4.0f}')
