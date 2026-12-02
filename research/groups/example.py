import json, pandas as pd, sys
S = '/root/.hermes/cache/scratch/groups'
X = pd.read_parquet(f'{S}/why.parquet'); W = pd.read_parquet(f'{S}/coin_wallets.parquet'); hub = set(pd.read_parquet(f'{S}/hubs.parquet').w)
T = pd.DataFrame([json.loads(l) for l in open(f'{S}/trace.jsonl')])
G = json.load(open(f'{S}/groups.json'))['strict']
pref = sys.argv[1]
gid = [v for v in set(G.values()) if v.startswith(pref)][0]
ms = [m for m, v in G.items() if v == gid]
R = X[X.mint.isin(ms)].sort_values('t0')
ww = W[W.mint.isin(ms) & ~W.wallet.isin(hub) & ~W.role.isin(['early', 'seller:bought_later'])]
cnt = ww.groupby('wallet').mint.nunique().sort_values(ascending=False)
link = cnt[cnt >= 2]
sh = lambda w: w[:4] + '..' + w[-3:]
print('link wallets (coins, roles):')
for w, n in link.items():
    print(' ', sh(w), n, ww[ww.wallet == w].role.value_counts().to_dict(), 'also in our winners:', X[(X.cls == 'win') & X.mint.isin(W[W.wallet == w].mint)].shape[0])
tc = T.set_index(['mint', 'kind'])
for r in R.itertuples():
    c = tc.loc[(r.mint, 'creator')] if (r.mint, 'creator') in tc.index else None
    s = tc.loc[(r.mint, 'seller')] if (r.mint, 'seller') in tc.index else None
    lw = [sh(w) for w in ww[ww.mint == r.mint].wallet if w in link.index]
    print(pd.to_datetime(r.t0, unit='s').strftime('%d %H:%M:%S'), f'{r.name[:18]:18s}', 'cr', sh(r.creator), f'dev {r.dev_sol:.2f} early {r.n_early} / {r.early_sol:.1f} SOL',
          f'crash {r.secs:.0f}s net {r.net_sol:+.3f} margin {r.margin:.1f}', 'vis_seen7d', round(r.vis_seen_7d, 2), 'xfer_sell_sh', round(r.crash_sol_never_bought, 2),
          '| funder', sh(c.funder) if c is not None and isinstance(c.funder, str) else '-', f'{c.fund_sol:.1f}SOL {c.fund_dt:.0f}s' if c is not None and isinstance(c.funder, str) else '',
          '| sent_to', sh(c.sent_to) if c is not None and isinstance(c.get('sent_to'), str) else '-', '| link', lw)
