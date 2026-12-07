"""check: subset path == rebin path (same bins) for a weighted + unweighted hour, and timing."""
import os, sys, time, numpy as np
os.environ.setdefault('PER', '2026-12-02..2026-12-02')
sys.argv = ['x']
import hourly as H
import lightgbm as lgb
print('lightgbm', lgb.__version__)
M, Xm, srs, names = H.load(); H.G.update(M=M, Xm=Xm, srs=srs, names=names)
for wg in ('hl6', 'none'):
    for rb in ('', '1'):
        os.environ['REBIN'] = rb
        out = f'{H.OUT}/GEN_H_{wg}_s1_2026-12-02_2026-12-02.parquet'
        for f in (out, out.replace('.parquet', '.times.csv')):
            if os.path.exists(f): os.remove(f)
        t = time.time(); print(H.job(f'GEN:H:{wg}:1'), f'{time.time()-t:.0f}s total', flush=True)
        import pandas as pd
        P = pd.read_parquet(out); os.rename(out, out + f'.rb{rb or 0}')
        print(wg, 'rebin' if rb else 'subset', 'p mean', P.p.mean(), 'times', pd.read_csv(out.replace('.parquet', '.times.csv')).secs.mean())
    a = pd.read_parquet(out + '.rb0'); b = pd.read_parquet(out + '.rb1')
    print(wg, 'max |dp| subset vs rebin', float(np.abs(a.p.to_numpy() - b.p.to_numpy()).max()))
