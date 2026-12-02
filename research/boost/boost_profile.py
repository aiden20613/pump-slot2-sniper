"""Profile the suspected BOOST agent wallet and the price path of its pools (one day of PumpSwap events)."""
import sys, pandas as pd, numpy as np
d = sys.argv[1]; AG = 'ARu4n5mFdZogZAravu7CcizaojWnS6oqka37gdLT5SZn'
T = pd.read_parquet(f'/root/aiden-bot/research/boost/out/amm-{d}.parquet')
T['px'] = T.pool_quote / T.pool_base           # quote per base unit, after the trade (pool reserves)
a = T[T.user == AG]
print('agent sells:', (~a.buy).sum(), ' buys:', a.buy.sum())
g = a[a.buy].groupby('pool').agg(n=('ts', 'size'), q=('quote', 'sum'), t0=('ts', 'min'), t1=('ts', 'max'))
g['dur'] = g.t1 - g.t0
print(g.describe(percentiles=[.1, .5, .9]).round(2).to_string())
print('total quote per pool, top values:', (g.q / 1e9).round(2).value_counts().head(5).to_dict())
sol = g[(g.q / 1e9).between(15, 20)]          # SOL-quoted pools (17.6 SOL)
print('SOL pools', len(sol), 'of', len(g))
# price path per SOL pool, relative to the price just before the agent's first buy
rows = []
for pool, r in sol.iterrows():
    x = T[T.pool == pool].sort_values(['slot', 'ts'])
    pre = x[x.ts < r.t0]
    if len(pre) == 0: continue
    p0 = pre.px.iloc[-1]
    def at(t):
        y = x[x.ts <= r.t0 + t]
        return y.px.iloc[-1] / p0 if len(y) else np.nan
    w = x[(x.ts >= r.t0) & (x.ts <= r.t0 + 300)]
    oth = x[(x.user != AG) & (x.ts >= r.t0) & (x.ts <= r.t0 + 300)]
    rows.append(dict(pool=pool, pre_s=r.t0 - pre.ts.iloc[0], n_pre=len(pre), peak5=w.px.max() / p0, low5=w.px.min() / p0,
                     m1=at(60), m3=at(180), m5=at(300), m10=at(600), m15=at(900),
                     oth_sell=oth[~oth.buy].quote.sum() / 1e9, oth_buy=oth[oth.buy].quote.sum() / 1e9))
R = pd.DataFrame(rows)
print('pools with a price path', len(R))
print(R.drop(columns='pool').describe(percentiles=[.1, .25, .5, .75, .9]).round(3).to_string())
for c in ['m1', 'm5', 'm10', 'm15']:
    print(c, 'share below graduation price', round((R[c] < 1).mean() * 100, 1), '%')
R.to_parquet(f'/root/aiden-bot/research/boost/out/boost-paths-{d}.parquet')
