"""Extension of targets.py to the newest recordings (6 Dec 02:00 -> now). Keeps every old row and its mid (old S0 files
are keyed by mid); adds 6 Dec launches from data/outcomes.jsonl (ret/secs/why) that have a relay CreateEvent and are not
in the old table; new mids start after the old max. Old 6 Dec rows get the latest outcome (last row per mint).
in: scratch/walletlink/pit/targets_all.parquet, x/CR_2026-12-0[56]_*, ext/x/CR_*  out: ext/targets_all.parquet"""
import glob, json
import pandas as pd
S = '/root/.hermes/cache/scratch/walletlink/pit'
C = ['mint', 'ts', 'slot', 'trig_slot', 'name', 'symbol', 'creator', 'ret', 'why', 'secs', 'dev_sol', 'day']
OLD = pd.read_parquet(f'{S}/targets_all.parquet')
O = pd.DataFrame([json.loads(l) for l in open('/root/aiden-bot/data/outcomes.jsonl')])
O = O[O.ts >= 1796515200].drop_duplicates('mint', keep='last')
fs = [f for f in glob.glob(f'{S}/x/CR_2026-12-0[56]_*.parquet') if '2026-12-06_02' not in f] + glob.glob(f'{S}/ext/x/CR_*.parquet')
CR = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).drop_duplicates('mint')
# refresh old 6 Dec rows from the latest outcomes
o = O.set_index('mint')
m6 = (OLD.day == '2026-12-06') & OLD.mint.isin(o.index)
for c in ('ret', 'why', 'secs'): OLD.loc[m6, c] = o.loc[OLD.loc[m6, 'mint'], c].values
D = O[~O.mint.isin(set(OLD.mint))].merge(CR[['mint', 'slot', 'name', 'symbol', 'creator']], on='mint', how='left')
print('6 Dec outcomes', len(O), 'new (not in old table)', len(D), 'with create event', int(D.slot.notna().sum()))
D = D[D.slot.notna()].copy(); D['slot'] = D.slot.astype('int64'); D['trig_slot'] = D.slot + 2; D['dev_sol'] = float('nan'); D['day'] = '2026-12-06'
D = D.sort_values(['ts', 'slot'], kind='stable'); D['mid'] = range(int(OLD.mid.max()) + 1, int(OLD.mid.max()) + 1 + len(D))
T = pd.concat([OLD, D[C + ['mid']]], ignore_index=True).sort_values(['ts', 'slot'], kind='stable').reset_index(drop=True)
assert T.mid.is_unique and T.mint.is_unique
T.to_parquet(f'{S}/ext/targets_all.parquet')
print(T.day.value_counts().sort_index().to_string(), '\nlast launch', pd.to_datetime(T.ts.max(), unit='s'))
