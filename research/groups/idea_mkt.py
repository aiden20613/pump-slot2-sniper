"""I2m: market-wide known-rugger list. Wallets (creator or slot0-1 buyer, non-hub) of ANY launch that crashed (<-40%, pipeline ret) and whose
crash was visible (ts+secs) before our coin's t0, within the last H hours. Skip if >=k of our coin's visible wallets are listed. Coins <=26 Nov only."""
import pandas as pd, numpy as np, glob
S = '/root/.hermes/cache/scratch/groups'
X = pd.read_parquet(f'{S}/why.parquet'); W = pd.read_parquet(f'{S}/coin_wallets.parquet'); hub = set(pd.read_parquet(f'{S}/hubs.parquet').w)
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'ret', 'secs']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-11-2*.parquet'))]).drop_duplicates('mint')
L = L[L.ret < -0.4]; L['tv'] = L.ts + L.secs.fillna(150)
E = pd.read_parquet(f'{S}/all_e01.parquet', columns=['mint', 'user']); CR = pd.read_parquet(f'{S}/all_cr.parquet', columns=['mint', 'creator'])
A = pd.concat([E.rename(columns={'user': 'w'}), CR.rename(columns={'creator': 'w'})]).merge(L[['mint', 'tv']], on='mint')
A = A[~A.w.isin(hub)].sort_values('tv')
WT = A.groupby('w').tv.apply(np.array).to_dict()
vis = {m: set(g.wallet) - hub for m, g in W[W.role.isin(['creator', 'early'])].groupby('mint')}
Xe = X[X.t0 < pd.Timestamp('2026-11-27', tz='UTC').timestamp()].copy()
for H in [1, 6, 24]:
    cnts = []
    for c in Xe.itertuples():
        n = 0
        for w in vis.get(c.mint, ()):
            a = WT.get(w)
            if a is None: continue
            i = np.searchsorted(a, c.t0)
            if i > 0 and a[i - 1] >= c.t0 - H * 3600: n += 1
        cnts.append(n)
    Xe[f'n{H}'] = cnts
    for k in [1, 2, 3, 5]:
        s = Xe[Xe[f'n{H}'] >= k]
        print(f'I2m H={H:2d}h k>={k}: rugs {int((s.cls=="rug").sum())}/{int((Xe.cls=="rug").sum())} winners {int((s.cls=="win").sum())}/{int((Xe.cls=="win").sum())} SOL saved {-s.net_sol.sum():+.3f}')
