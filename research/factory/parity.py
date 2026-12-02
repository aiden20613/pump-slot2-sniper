"""parity: rebuilt traces (incl. 28 Nov) vs research/traces scratch traces on old launches; F1 26-27 Nov scores vs stored."""
import sys, glob, os, numpy as np, pandas as pd
F = '/root/.hermes/cache/scratch/factory'; T = '/root/.hermes/cache/scratch/traces'
sys.path.insert(0, '/root/aiden-bot/research/factory'); from wf import TRALL
a = pd.read_parquet(f'{F}/traces.parquet', columns=['mint'] + TRALL + ['c_w_known']).set_index('mint')
b = pd.read_parquet(f'{T}/traces.parquet', columns=['mint'] + TRALL + ['c_w_known']).set_index('mint')
a = a.reindex(b.index)
bad = []
for c in TRALL + ['c_w_known']:
    eq = np.isclose(a[c].to_numpy(float), b[c].to_numpy(float), equal_nan=True, rtol=1e-9, atol=1e-12).mean()
    if eq < 0.9999: bad.append((c, round(eq * 100, 3)))
print('traces parity (old launches):', 'all >= 99.99%' if not bad else bad)
for s in (1, 2, 3, 4):
    for d in ('2026-11-26', '2026-11-27'):
        f1 = f'{F}/scores/F1_s{s}_{d}.parquet'; f0 = f'{T}/scores/F1_s{s}_{d}.parquet'
        if os.path.exists(f1) and os.path.exists(f0):
            x = pd.read_parquet(f1).set_index('mint'); y = pd.read_parquet(f0).set_index('mint').reindex(x.index)
            print(s, d, 'scores max abs diff', float(np.nanmax(np.abs(x.s - y.s))), 'cut', x.cut.iloc[0], y.cut.iloc[0])
