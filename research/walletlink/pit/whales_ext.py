"""whales.py on the extended data (old x/ files except 6 Dec 02, plus ext/x/ for 6 Dec 02 -> now).
out: ext/launch_pit.parquet, ext/s0.parquet, ext/whales_all.txt, ext/whales_new.txt (whales not in the old whales_all.txt)"""
import glob
import pandas as pd
S = '/root/.hermes/cache/scratch/walletlink/pit'; E = f'{S}/ext'
T = pd.read_parquet(f'{E}/targets_all.parquet')
def files(p): return [f for f in glob.glob(f'{S}/x/{p}_*.parquet') if '2026-12-06_02' not in f] + glob.glob(f'{E}/x/{p}_*.parquet')
W = pd.concat([pd.read_parquet(f) for f in files('W')], ignore_index=True).drop_duplicates(['sig', 'mint', 'user', 'sol'])
S0 = pd.concat([pd.read_parquet(f) for f in files('S0')], ignore_index=True).drop_duplicates(['sig', 'mid', 'user', 'sol', 'isb'])
S0.to_parquet(f'{E}/s0.parquet')
m = T[['mint', 'mid', 'ts', 'trig_slot', 'creator']]
X = W.merge(m, on='mint')
X = X[(X.slot > X.trig_slot) & (X.user != X.creator) & (X.ets >= X.ts) & (X.ets <= X.ts + 180)].sort_values(['mid', 'slot', 'ets'])
fw = X.groupby('mid').first()
T['w_ets'] = fw.ets.reindex(T.mid).values; T['w_user'] = fw.user.reindex(T.mid).values; T['w_sol'] = fw.sol.reindex(T.mid).values
T['whale'] = T.w_sol.notna()
cs = S0.merge(T[['mid', 'slot', 'creator']], on='mid', suffixes=('', '_c'))
dv = cs[(cs.user == cs.creator) & (cs.isb == 1) & (cs.slot == cs.slot_c)].groupby('mid').sol.sum()
T['dev_relay'] = dv.reindex(T.mid).fillna(0).values
x = T[T.day == '2026-12-05']
print('5 Dec dev_sol == creator buys in create slot', round(float((abs(x.dev_sol - x.dev_relay) < 1e-6).mean()), 4), 'n', len(x))
T.loc[T.day == '2026-12-06', 'dev_sol'] = T.loc[T.day == '2026-12-06', 'dev_relay']
T['dev4'] = T.dev_sol.round(4)
T.to_parquet(f'{E}/launch_pit.parquet')
old = pd.read_parquet(f'{S}/launch_pit.parquet')[['mint', 'whale', 'w_user']]
c = T.merge(old, on='mint', suffixes=('', '_old'))
print('agreement with old launch_pit on old rows: whale flag', round(float((c.whale == c.whale_old).mean()), 5), 'whales', int(c.whale.sum()), int(c.whale_old.sum()))
print(T.groupby('day').agg(n=('mid', 'size'), whale=('whale', 'sum')).to_string())
wl = T[T.whale].sort_values('w_ets').w_user.drop_duplicates()
open(f'{E}/whales_all.txt', 'w').write('\n'.join(wl) + '\n')
oldw = {l.strip() for l in open(f'{S}/whales_all.txt') if l.strip()}
new = [w for w in wl if w not in oldw]
open(f'{E}/whales_new.txt', 'w').write('\n'.join(new) + '\n')
print('whale wallets total', len(wl), 'new', len(new))
