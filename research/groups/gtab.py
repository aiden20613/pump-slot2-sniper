import json, pandas as pd, numpy as np, sys
S = '/root/.hermes/cache/scratch/groups'
lvl = sys.argv[1] if len(sys.argv) > 1 else 'strict'
G = json.load(open(f'{S}/groups.json'))[lvl]
C = pd.read_parquet(f'{S}/coins.parquet'); W = pd.read_parquet(f'{S}/coin_wallets.parquet'); hub = set(pd.read_parquet(f'{S}/hubs.parquet').w)
T = pd.DataFrame([json.loads(l) for l in open(f'{S}/trace.jsonl')])
C['g'] = C.mint.map(G)
W = W.merge(C[['mint', 'cls', 'g']], on='mint')
R = C[C.cls == 'rug']
gs = R.groupby('g').agg(rugs=('mint', 'size'), sol=('net_sol', 'sum'), first=('t0', 'min'), last=('t0', 'max'),
                        names=('name', lambda s: ', '.join(pd.Series(s).value_counts().index[:4])),
                        dev=('dev_sol', 'median'), early_sol=('early_sol', 'median'), secs=('secs', 'median')).sort_values('rugs', ascending=False)
rows = []
for g, r in gs.head(15).iterrows():
    ms = set(R[R.g == g].mint); ww = W[W.mint.isin(ms) & ~W.wallet.isin(hub)]
    if lvl == 'strict': ww = ww[~ww.role.isin(['early', 'seller:bought_later'])]
    cnt = ww.groupby('wallet').mint.nunique()
    link = set(cnt[cnt >= 2].index)
    # RPC link wallets
    tl = T[T.mint.isin(ms)]
    fl = pd.concat([tl.funder, tl.tok_from, tl.sent_to]).dropna().value_counts()
    linkr = set(fl[fl >= 2].index)
    allw = set(ww.wallet) | set(fl.index)
    wins_any = W[(W.cls == 'win') & W.wallet.isin(link | linkr)].mint.nunique()
    wins_sol = C[C.mint.isin(W[(W.cls == 'win') & W.wallet.isin(link | linkr)].mint)].net_sol.sum()
    days = pd.to_datetime(R[R.g == g].t0, unit='s').dt.strftime('%d').unique()
    rows.append(dict(g=g[:13], rugs=r.rugs, sol=round(r.sol, 3), wallets=len(allw), link_coin=len(link), link_rpc=len(linkr), days=','.join(sorted(days)),
                     win_shared=wins_any, win_sol=round(wins_sol, 3), dev=round(r.dev, 2), early=round(r.early_sol, 1), secs=round(r.secs, 1), names=r.names[:50]))
print(pd.DataFrame(rows).to_string())
print('singletons', (gs.rugs == 1).sum(), 'sol', gs[gs.rugs == 1].sol.sum().round(3), 'in groups>=3:', gs[gs.rugs >= 3].rugs.sum(), gs[gs.rugs >= 3].sol.sum().round(3), 'total', gs.sol.sum().round(3))
gs.to_csv(f'{S}/groups_{lvl}.csv')
