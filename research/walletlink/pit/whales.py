"""Whale events for all 7 days from the relay extract (same definition as research/whale/analyze.py):
first buy >= 15 SOL on a table launch, slot > trig_slot (after our slot-2 buy), user != creator, within 180 s of create.
Also: slot 0-1 buyers table, dev_sol check on 5 Dec and fill for 6 Dec.
out: pit/launch_pit.parquet (targets + w_ets/w_user/w_sol + dev4), pit/s0.parquet, pit/whales_all.txt (time-ordered)"""
import glob
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/walletlink/pit'
T = pd.read_parquet(f'{S}/targets_all.parquet')
W = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/x/W_*.parquet')], ignore_index=True).drop_duplicates(['sig', 'mint', 'user', 'sol'])
S0 = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/x/S0_*.parquet')], ignore_index=True).drop_duplicates(['sig', 'mid', 'user', 'sol', 'isb'])
S0.to_parquet(f'{S}/s0.parquet')
m = T[['mint', 'mid', 'ts', 'trig_slot', 'creator']]
X = W.merge(m, on='mint')
X = X[(X.slot > X.trig_slot) & (X.user != X.creator) & (X.ets >= X.ts) & (X.ets <= X.ts + 180)].sort_values(['mid', 'slot', 'ets'])
fw = X.groupby('mid').first()
T['w_ets'] = fw.ets.reindex(T.mid).values; T['w_user'] = fw.user.reindex(T.mid).values; T['w_sol'] = fw.sol.reindex(T.mid).values
T['whale'] = T.w_sol.notna()
# dev_sol: creator's own buys in the create slot
cs = S0.merge(T[['mid', 'slot', 'creator']], on='mid', suffixes=('', '_c'))
dv = cs[(cs.user == cs.creator) & (cs.isb == 1) & (cs.slot == cs.slot_c)].groupby('mid').sol.sum()
T['dev_relay'] = dv.reindex(T.mid).fillna(0).values
for d in ('2026-12-04', '2026-12-05'):
    x = T[T.day == d]
    print(d, 'dev_sol == creator buys in create slot (|diff|<1e-6):', round(float((abs(x.dev_sol - x.dev_relay) < 1e-6).mean()), 4), 'n', len(x))
T.loc[T.day == '2026-12-06', 'dev_sol'] = T.loc[T.day == '2026-12-06', 'dev_relay']
T['dev4'] = T.dev_sol.round(4)
T.to_parquet(f'{S}/launch_pit.parquet')
# check vs in-sample launch table
A = pd.read_parquet('/root/.hermes/cache/scratch/whale/launch_whale.parquet')[['mint', 'whale', 'w_user', 'w_ets']]
c = T.merge(A, on='mint', suffixes=('', '_old'))
print('in-sample whale flag agreement', round(float((c.whale == c.whale_old).mean()), 5), 'whale coins new/old', int(c.whale.sum()), int(c.whale_old.sum()),
      'same user', round(float((c[c.whale & c.whale_old].w_user == c[c.whale & c.whale_old].w_user_old).mean()), 4))
print(T.groupby('day').agg(n=('mid', 'size'), whale=('whale', 'sum')))
wl = T[T.whale].sort_values('w_ets').w_user.drop_duplicates()
open(f'{S}/whales_all.txt', 'w').write('\n'.join(wl) + '\n')
print('whale wallets total', len(wl))
