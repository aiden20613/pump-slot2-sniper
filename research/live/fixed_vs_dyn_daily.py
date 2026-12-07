"""Daily P&L, V1F (no purple, no factory), dynamic q98 vs fixed 0.020/0.025/0.030, mean of 4 seeds, at the CURRENT size (1.5x)."""
import numpy as np, pandas as pd
C = '/root/aiden-bot/research/f1fix/cache'
M = pd.read_parquet(f'{C}/meta.parquet', columns=['mint', 'ts', 'ret']).drop_duplicates('mint').set_index('mint')
E = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MU = np.array([.5, 1, 1, 1, 2]); BASE = 0.06375
days = pd.date_range('2026-10-30', '2026-12-02').strftime('%Y-%m-%d')
rows = []
for s in (1, 2, 3, 4):
    x = pd.concat([pd.read_parquet(f'{C}/scores/V1F_s{s}_{d}.parquet') for d in days]).set_index('mint').join(M, how='inner').dropna(subset=['ret'])
    for lab, t in (('dynamic', None), ('fix.020', 0.020), ('fix.025', 0.025), ('fix.030', 0.030)):
        cut = x.cut if t is None else pd.Series(t, index=x.index)
        k = x[x.s >= cut]; m = (k.s - cut[k.index]).to_numpy()
        sol = BASE * MU[np.searchsorted(E, m, 'left')] * (k.ret.to_numpy() + 0.006) - 0.0006
        d = pd.Series(sol, index=k.day).groupby(level=0).sum()
        for day, v in d.items(): rows.append((day, lab, s, v, (k.day == day).sum()))
D = pd.DataFrame(rows, columns=['day', 'rule', 'seed', 'sol', 'n']).groupby(['day', 'rule']).agg(sol=('sol', 'mean'), n=('n', 'mean')).unstack('rule')
cut1 = pd.concat([pd.read_parquet(f'{C}/scores/V1F_s1_{d}.parquet', columns=['day', 'cut']).head(1) for d in days]).set_index('day').cut
print('day     line(s1)  dynamic        fixed .020     fixed .025     fixed .030     (SOL at 1.5x, buys)')
for day, r in D.iterrows():
    print(f"{day[5:]}   {cut1.get(day, np.nan):.3f}   " + '  '.join(f"{r[('sol', k)]:+6.3f} ({r[('n', k)]:3.0f})" for k in ('dynamic', 'fix.020', 'fix.025', 'fix.030')))
t = D['sol'].sum(); print('TOTAL            ' + '  '.join(f"{t[k]:+7.2f}      " for k in ('dynamic', 'fix.020', 'fix.025', 'fix.030')))
w = (D['sol']['fix.025'] > D['sol']['dynamic']).sum(); print(f'days fixed .025 beat dynamic: {w} of {len(D)}; worst day dynamic {D["sol"]["dynamic"].min():+.3f}, fixed .025 {D["sol"]["fix.025"].min():+.3f}')
