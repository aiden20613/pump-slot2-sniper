"""5 Dec (today, partial, no launch-outcome table yet): whale buys >=15 SOL by non-creator wallets on coins created today, per folded name."""
import glob, collections, time, sys
import pandas as pd
sys.argv = ['x']; exec(open('analyze.py').read().split("T = pd.read_parquet")[0])  # fold(), wl(), constants only
S = '/root/.hermes/cache/scratch/whale/ev'
CR = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/CR_2026-12-05_*.parquet')]).drop_duplicates('mint')
W = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/W_2026-12-05_*.parquet')]).drop_duplicates(['mint', 'slot', 'sol', 'user'])
W = W.merge(CR, on='mint'); W = W[W.user != W.creator]
# only buys at least 2 slots after the coin's first trade seen today (drops create-tx / bundle buys)
W['fold'] = W.name.map(fold)
first_slot = W.groupby('mint').slot.transform('min')
nm = CR.assign(fold=CR.name.map(fold)).fold.value_counts()
g = W.sort_values('ets').groupby('mint').first().reset_index()
g = g[g.vsr - g.sol > 32]   # curve already above ~32 SOL before the buy -> not a create/slot-0 bundle
g['copies_today'] = g.fold.map(nm)
print(f'5 Dec 00:00-{time.strftime("%H:%M", time.gmtime(W.ets.max()))} UTC: {len(CR)} creates seen, {len(g)} coins with a whale buy (>=15 SOL, non-creator, curve >32 SOL before it)')
print('top whale wallets today:', ', '.join(f'{wl(u)} x{n}' for u, n in g.user.value_counts().head(8).items()))
a = g.groupby('fold').agg(name=('name', 'first'), whale_coins=('mint', 'size'), copies_today=('copies_today', 'first'), first_whale=('ets', 'min'),
                          wallets=('user', lambda x: ','.join(f'{wl(k)}x{v}' for k, v in collections.Counter(x).most_common(2)))).sort_values('whale_coins', ascending=False)
a['first_whale'] = a.first_whale.map(lambda t: time.strftime('%H:%M', time.gmtime(t)))
print(a[a.copies_today >= 2].head(15).to_string())
