import pandas as pd
S = '/root/.hermes/cache/scratch/groups'
C = pd.read_parquet(f'{S}/coins.parquet'); W = pd.read_parquet(f'{S}/coin_wallets.parquet')
TR = pd.read_parquet(f'{S}/our_trades.parquet'); O = pd.read_parquet(f'{S}/our.parquet')
import glob
CR = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/x/2026-11-2[4-7]*.cr.parquet')]).drop_duplicates('mint').set_index('mint')
last = TR.sort_values('ets').groupby('mint').sig.last()
t = []
def crow(r, rug):
    if r.mint not in CR.index: return
    t.append(dict(wallet=r.creator, t0=int(r.t0), trug=int(r.t0 + (r.secs or 10)), kind='creator', mint=r.mint, rug=rug,
                  before_sig=CR.loc[r.mint, 'sig'], after_sig=last.get(r.mint)))
for r in C[C.cls == 'rug'].itertuples():
    crow(r, True)
    s = W[(W.mint == r.mint) & W.role.str.startswith('seller') & (W.wallet != r.creator)].sort_values('sol', ascending=False).head(1)
    for x in s.itertuples():
        ts = TR[(TR.mint == r.mint) & (TR.user == x.wallet) & (TR.is_buy == 0)].sort_values('ets')
        t.append(dict(wallet=x.wallet, t0=int(ts.ets.iloc[0]), trug=int(ts.ets.iloc[0]), kind='seller', mint=r.mint, rug=True, before_sig=ts.sig.iloc[0], after_sig=None))
for r in C[C.cls == 'win'].sample(30, random_state=1).itertuples(): crow(r, False)
T = pd.DataFrame(t).drop_duplicates(['wallet', 'kind'])
print(len(T), T.kind.value_counts().to_dict(), T.before_sig.isna().sum()); T.to_parquet(f'{S}/tasks.parquet')
