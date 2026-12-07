"""Compact Discord tables from runs_final.csv / daily_final.csv -> final_tables.txt"""
import numpy as np, pandas as pd
K = '/root/aiden-bot/research/skidea'; BL = 'V1F|f0.2'
G = pd.read_csv(f'{K}/runs_final.csv'); D = pd.read_csv(f'{K}/daily_final.csv')
LAB = {'V1F|f0.2': 'BASE live V1F+veto', 'V1F_L3|f0.2': 'I1 late-fill', 'V1F_NC|f0.2': 'I2 name-copy',
       'V1F|f0.2+ag_V1F_L3': 'I4 &I1 agree', 'V1F|f0.2+ag_fp': 'I4 &fp agree', 'V1F|f0.2+ag_V0': 'I4 &F1 agree',
       'V1F|f0.2+fq10': 'I5a veto+fac10%', 'V1F|f0.2+fq20': 'I5a veto+fac20%', 'V1F|fq20': 'I5a fac20% no veto',
       'V1F|f0.2+dq10': 'I5b veto+deep10%', 'V1F|f0.2+dq15': 'I5b veto+deep15%', 'V1F|f0.2+dq20': 'I5b veto+deep20%',
       'V1F|f0.2+dq30': 'I5b veto+deep30%', 'V1F|dq20': 'I5b deep20% no veto',
       'V1F_L3|f0.2+dq10': 'I1+deep10%', 'V1F_L3|f0.2+dq15': 'I1+deep15%', 'V1F_L3|f0.2+dq20': 'I1+deep20%',
       'V1F_NC|f0.2+dq15': 'I2+deep15%', 'V1F_NC|f0.2+dq20': 'I2+deep20%', 'V1F|off': 'V1F no veto'}
def per(p):
    g = G[G.per == p]; b = g[g['var'] == BL].set_index('seed'); o = {}
    for v, x in g.groupby('var'):
        x = x.set_index('seed'); c = x.index.intersection(b.index)
        o[v] = dict(s=x.sol_day.mean(), dm=x.dd.mean(), dw=x.dd.min(), bt=int((x.dd[c] > b.dd[c] + 1e-12).sum()), n=len(c),
                    pf=100 * x.sol_day[c].mean() / b.sol_day[c].mean(), rug=x.rug.mean(), buys=x.buys_day.mean())
    return o
P = {p: per(p) for p in ('TUNE', 'TEST', 'NEW', 'D2')}
vs = [v for v in LAB if v in P['TUNE']]
def ok(v): return v != BL and all(P[p][v]['bt'] >= 3 and P[p][v]['pf'] >= 90 for p in ('TUNE', 'TEST'))
vs.sort(key=lambda v: -(P['TUNE'][v]['dm'] + P['TEST'][v]['dm']))
out = ['SIMULATED, 4 seeds, live rule. Per period: SOL/day | max DD mean (worst seed) | seeds with smaller DD than BASE | profit vs BASE.',
       'Sorted by TUNE+TEST mean DD. PASS = DD better on >= 3/4 seeds in TUNE AND TEST with >= 90% profit in both.', '',
       f"{'variant':20s} {'TUNE 30Oct-16Nov':24s} {'TEST 17-25Nov':24s} pass"]
for v in vs:
    c = [f"{P[p][v]['s']:+.2f} {P[p][v]['dm']:+.2f}({P[p][v]['dw']:+.2f}) {'-  ' if v == BL else str(P[p][v]['bt']) + '/4'} {P[p][v]['pf']:3.0f}%" for p in ('TUNE', 'TEST')]
    out.append(f"{LAB[v]:20s} {c[0]:24s} {c[1]:24s} {'PASS' if ok(v) else ('-' if v == BL else 'fail')}")
out += ['', f"{'variant':20s} {'NEW 26Nov-1Dec':24s} {'2 Dec to 17:30 (not clean)':24s}"]
for v in vs:
    c = [f"{P[p][v]['s']:+.2f} {P[p][v]['dm']:+.2f}({P[p][v]['dw']:+.2f}) {'-  ' if v == BL else str(P[p][v]['bt']) + '/4'} {P[p][v]['pf']:3.0f}%" for p in ('NEW', 'D2')]
    out.append(f"{LAB[v]:20s} {c[0]:24s} {c[1]:24s}")
out += ['', 'buys/day and rug% (TEST):'] + [f"  {LAB[v]:20s} {P['TEST'][v]['buys']:4.0f}/d  rug {P['TEST'][v]['rug']:4.1f}%" for v in vs]
SEL = [BL, 'V1F|f0.2+dq10', 'V1F|f0.2+dq15', 'V1F|f0.2+dq20', 'V1F_L3|f0.2+dq15', 'V1F_L3|f0.2', 'V1F|f0.2+ag_V1F_L3']
SEL = [v for v in SEL if v in vs]
d = D[D.day >= '2026-11-26'].groupby(['var', 'day']).sol.mean().unstack(0)
out += ['', 'per day SOL (mean of 4 seeds; 2 Dec = to 17:30):', 'day   ' + ' '.join(f'{LAB[v][:11]:>11s}' for v in SEL)]
for day, r in d.iterrows(): out.append(f'{day[5:]} ' + ' '.join(f'{r[v]:+11.2f}' for v in SEL))
out += ['', 'per seed max DD TUNE / TEST:']
for v in SEL:
    x = G[G['var'] == v].pivot(index='seed', columns='per', values='dd')
    out.append(f"  {LAB[v]:20s} " + '  '.join(f"s{s} {x.loc[s, 'TUNE']:+.2f}/{x.loc[s, 'TEST']:+.2f}" for s in x.index))
open(f'{K}/final_tables.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
