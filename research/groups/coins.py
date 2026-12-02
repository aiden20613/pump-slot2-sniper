"""Per our coin: creator, dev buy, slot 0-1 buyers, rug sellers. -> groups/coins.parquet, groups/coin_wallets.parquet"""
import glob, pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/groups'
O = pd.read_parquet(f'{S}/our.parquet')
fs = [f for f in sorted(glob.glob(f'{S}/x/*.tr.parquet')) if f.split('/')[-1][:10] >= '2026-11-24']
TR = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
TR = TR[TR.mint.isin(O.mint)].drop_duplicates(['sig', 'ei'])
CR = pd.concat([pd.read_parquet(f.replace('.tr.', '.cr.')) for f in fs], ignore_index=True).drop_duplicates('mint')
TR.to_parquet(f'{S}/our_trades.parquet')
rows = []; wrows = []
for o in O.itertuples():
    t = TR[TR.mint == o.mint].sort_values(['slot', 'ets'])
    c = CR[CR.mint == o.mint]
    cr = o.creator; signer = c.user.iloc[0] if len(c) else None
    e01 = t[(t.rel <= 1)]
    dev = e01[(e01.user == cr) & (e01.is_buy == 1)].sol.sum()
    b01 = e01[(e01.is_buy == 1) & (e01.user != cr)].groupby('user').sol.sum()
    for w, s in b01.items(): wrows.append((o.mint, w, 'early', s))
    wrows.append((o.mint, cr, 'creator', dev))
    if signer and signer != cr: wrows.append((o.mint, signer, 'signer', 0.0))
    # rug sellers: sells in [entry_slot-2, sale_slot+1]; wallets covering >= 70% of that sell SOL (min 0.3 SOL)
    sellers = []; crash_sol = 0; seller_bought = None
    if o.sale_slot and o.entry_slot:
        w = t[(t.is_buy == 0) & (t.slot >= o.entry_slot - 2) & (t.slot <= o.sale_slot + 1)]
        g = w.groupby('user').sol.sum().sort_values(ascending=False)
        crash_sol = g.sum(); cum = 0
        for u, s in g.items():
            if s < 0.3 or cum >= 0.7 * crash_sol: break
            sellers.append(u); cum += s
            bought = t[(t.user == u) & (t.is_buy == 1)]
            how = 'creator' if u == cr else ('early01' if (bought.rel <= 1).any() else ('bought_later' if len(bought) else 'never_bought'))
            wrows.append((o.mint, u, 'seller:' + how, s))
    rows.append(dict(mint=o.mint, name=o.name, symbol=o.symbol, t0=o.t0, cls=o.cls, ret=o.ret, net_sol=o.net_sol, secs=o.secs,
                     creator=cr, signer=signer, dev_sol=dev, n_early=len(b01), early_sol=b01.sum(), n_sellers=len(sellers),
                     crash_sell_sol=crash_sol, has_tr=len(t) > 0, n_tr=len(t), score=o.score, cutoff=o.cutoff))
C = pd.DataFrame(rows); W = pd.DataFrame(wrows, columns=['mint', 'wallet', 'role', 'sol'])
C.to_parquet(f'{S}/coins.parquet'); W.to_parquet(f'{S}/coin_wallets.parquet')
print(C.has_tr.mean(), C.groupby('cls')[['dev_sol', 'n_early', 'early_sol', 'n_sellers', 'crash_sell_sol', 'secs']].median())
print(W[W.mint.isin(C[C.cls == 'rug'].mint)].role.value_counts())
print(W[W.mint.isin(C[C.cls == 'win'].mint)].role.value_counts())
