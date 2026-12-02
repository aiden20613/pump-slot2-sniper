import json, pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/groups'
X = pd.read_parquet(f'{S}/why.parquet'); W = pd.read_parquet(f'{S}/coin_wallets.parquet'); hub = set(pd.read_parquet(f'{S}/hubs.parquet').w)
T = pd.DataFrame([json.loads(l) for l in open(f'{S}/trace.jsonl')])
E = pd.read_parquet(f'{S}/all_e01.parquet', columns=['mint', 'user', 'ts']); CR = pd.read_parquet(f'{S}/all_cr.parquet', columns=['mint', 'creator', 'ts', 'name'])
A = pd.concat([E.rename(columns={'user': 'w'}), CR[['mint', 'creator', 'ts']].rename(columns={'creator': 'w'})]).drop_duplicates(['mint', 'w'])
A = A[~A.w.isin(hub)]
G = json.load(open(f'{S}/groups.json'))
out = {}
for lv, top in [('strict', 6), ('loose', 3)]:
    g = X[X.cls == 'rug'].mint.map(G[lv]); vc = g.value_counts()
    for gid in vc.index[:top]:
        ms = set(X[X.cls == 'rug'][g == gid].mint)
        ww = W[W.mint.isin(ms) & ~W.wallet.isin(hub)]
        cnt = ww.groupby('wallet').mint.nunique()
        allw = set(ww.wallet) | set(pd.concat([T[T.mint.isin(ms)].funder, T[T.mint.isin(ms)].tok_from]).dropna())
        a = A[A.w.isin(allw)]
        per = a.groupby('mint').agg(n=('w', 'nunique'), ts=('ts', 'min'))
        per['day'] = pd.to_datetime(per.ts, unit='s').dt.strftime('%m-%d')
        d2 = per[per.n >= 2].groupby('day').size(); d1 = per.groupby('day').size()
        key = f'{lv}:{gid[:8]}:{len(ms)}rugs'
        out[key] = pd.DataFrame({'>=1w': d1, '>=2w': d2}).fillna(0).astype(int)
        # our winners touching group wallets
        wins = X[(X.cls == 'win') & X.mint.isin(W[W.wallet.isin(allw)].mint)]
        print(key, 'group wallets', len(allw), 'creator wallets', ww[ww.role == 'creator'].wallet.nunique(), 'wallets in >=2 rugs', int((cnt >= 2).sum()),
              '| our winners sharing any group wallet', len(wins), round(wins.net_sol.sum(), 3))
        print(out[key].T.to_string())
