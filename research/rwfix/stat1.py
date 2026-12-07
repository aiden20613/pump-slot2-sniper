"""stage-1 facts: how often the live 'busiest early wallet' is a buy-everything wallet (c1 > 20 or c6 > 60), overall and on BASE picks"""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import *
T = '/root/aiden-bot/research/traps/cache'
X = pd.read_parquet(f'{C}/../../rwfix/cache/rwx.parquet'.replace('facgate/cache/../../', ''))
X = X[X.day >= '2026-10-24']
busy = (X.lv_max_1h > 20) | (X.lv_max_6h > 60)
print('launches 24 Oct-4 Dec', len(X), 'busiest early wallet is buy-everything (re-impl max counts):',
      round(100 * ((X.re_max_1h > 20) | (X.re_max_6h > 60)).mean(), 1), '%')
G = load_g(); S = load_scores('ALL', 1); Y = sim(picks_rule(S, G))
P = X[X.mint.isin(Y.mint)]
print('BASE seed-1 picks', len(Y), 'with buy-everything busiest wallet', round(100 * ((P.re_max_1h > 20) | (P.re_max_6h > 60)).mean(), 1), '%')
for per in PER:
    yy = Y[Y.per == per]; pp = X[X.mint.isin(yy.mint)]
    b = (pp.re_max_1h > 20) | (pp.re_max_6h > 60)
    print(f'  {per}: picks {len(yy)}  busy-wallet share {100*b.mean():.0f}%  live rw_crash_6h mean {pp.lv_crash_6h.mean():.3f}  D crash mean {pp.rwD_crash_6h.mean():.3f}  rwD NaN {100*pp.rwD_crash_6h.isna().mean():.0f}%')
