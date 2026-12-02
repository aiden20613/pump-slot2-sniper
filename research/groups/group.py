"""Union-find groups over our rug coins. Edges: a coin's operator wallets (creator, signer, rug sellers, non-hub slot 0-1 buyers)
+ RPC links (creator funder, seller token source, creator's SOL destination). Hubs (generic bots/exchanges) never link."""
import json, pandas as pd, numpy as np
from collections import defaultdict
S = '/root/.hermes/cache/scratch/groups'
C = pd.read_parquet(f'{S}/coins.parquet'); W = pd.read_parquet(f'{S}/coin_wallets.parquet')
T = pd.DataFrame([json.loads(l) for l in open(f'{S}/trace.jsonl')])
E = pd.read_parquet(f'{S}/all_e01.parquet', columns=['mint', 'user', 'ts']); CR = pd.read_parquet(f'{S}/all_cr.parquet', columns=['mint', 'ts', 'creator', 'user'])
t7 = pd.Timestamp('2026-11-21', tz='UTC').timestamp()
act = E[E.ts >= t7].groupby('user').mint.nunique()          # slot 0-1 launches since 21 Nov (all market)
HUB_N = 100
hub = set(act[act >= HUB_N].index)
# RPC hubs: funders/token sources seen for >=20 traced wallets
fcnt = pd.concat([T.funder, T.tok_from, T.sent_to]).value_counts()
hub |= set(fcnt[fcnt >= 20].index)
print('hub wallets', len(hub))
par = {}
def f(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
def u(a, b): par[f(a)] = f(b)
W['r'] = W.role.str.split(':').str[0]
rug = set(C[C.cls == 'rug'].mint)
LV = {}
for lvl in ['strict', 'loose']:
    par.clear()
    for m, g in W[W.mint.isin(rug)].groupby('mint'):
        node = 'coin:' + m; f(node)
        for w, r, role in zip(g.wallet, g.r, g.role):
            if w in hub: continue
            if lvl == 'strict' and r == 'early': continue
            if lvl == 'strict' and role == 'seller:bought_later': continue
            u(node, w)
    for t in T.itertuples():
        for x in [t.funder, t.tok_from, getattr(t, 'sent_to', None)]:
            if isinstance(x, str) and x not in hub: u(t.wallet, x)
    comp = {m: f('coin:' + m) for m in rug}
    LV[lvl] = comp
    cs = pd.Series(comp).value_counts()
    print(lvl, 'rugs', len(rug), 'components', len(cs), 'size dist', cs.value_counts().sort_index().to_dict())
json.dump({k: v for k, v in LV.items()}, open(f'{S}/groups.json', 'w'))
pd.Series(sorted(hub)).to_frame('w').to_parquet(f'{S}/hubs.parquet')
