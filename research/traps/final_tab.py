"""Per-seed table for key variants + 'not worse' counts. usage: final_tab.py TAG VARS"""
import sys, pandas as pd, numpy as np
R = '/root/aiden-bot/research/traps'
TAG = sys.argv[1]; VARS = sys.argv[2].split(',')
G = pd.read_csv(f'{R}/runs_{TAG}.csv')
b = G[G['var'] == 'V1F'].set_index(['seed', 'per'])
print('SOL/day and max DD per seed (s1..s4); vs V1F: better/equal/worse DD count over 4 seeds')
for v in VARS:
    g = G[G['var'] == v].set_index(['seed', 'per'])
    print(f'\n{v}')
    for per in ('TUNE', 'TEST', 'NEW', 'D2-4'):
        x = g.xs(per, level='per'); y = b.xs(per, level='per')
        d = (x.dd - y.dd).round(4); bt, eq, wo = (d > 0).sum(), (d == 0).sum(), (d < 0).sum()
        print(f'  {per:5s} sol/day ' + ' '.join(f'{a:+.2f}' for a in x.sol_day) + f'  mean {x.sol_day.mean():+.3f} | DD ' +
              ' '.join(f'{a:.2f}' for a in x.dd) + f'  worst {x.dd.min():.2f} | better/eq/worse {bt}/{eq}/{wo} | profit {100*x.sol.sum()/y.sol.sum():.0f}%'
              f' | rug {x.rug.mean():.1f}% buys/day {x.buys_day.mean():.0f} 2x-legs {x.n2x.mean():.0f}')
