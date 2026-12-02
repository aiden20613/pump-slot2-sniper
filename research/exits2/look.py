"""Inspect sim2 BASE vs stored mismatches for one day."""
import sys, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/exits2'; day = sys.argv[1]
T = pd.read_parquet(f'{S}/targets.parquet'); T = T[T.day == day]
R = pd.read_parquet(f'{S}/sim/{day}.parquet'); t = T.merge(R, on='mid', how='inner')
t = t[t.ret.notna() & ~t.gap.fillna(False)]
t['d'] = t.ret_BASE - t.ret; bad = t[t.d.abs() >= 1e-3]
print('n', len(t), 'bad', len(bad), 'stored why of bad', bad.why.value_counts().to_dict(), 'sim why', bad.why_BASE.value_counts().to_dict())
print('hole share bad', bad.hole.mean(), 'all', t.hole.mean())
print('ntr bad median', bad.ntr.median(), 'all', t.ntr.median()); print('d quantiles', bad.d.quantile([.1, .25, .5, .75, .9]).round(4).to_dict())
print('secs bad stored vs sim', (bad.secs - bad.secs_BASE).describe().round(2).to_dict())
print(bad[['mint', 'ret', 'ret_BASE', 'why', 'why_BASE', 'secs', 'secs_BASE', 'ntr', 'hole']].head(15).to_string())
T2 = T[~T.mid.isin(R.mid) & T.ret.notna()]; print('no path: n', len(T2), 'stored why', T2.why.value_counts().to_dict(), 'ret q', T2.ret.quantile([.05, .5, .95]).round(4).to_dict())
