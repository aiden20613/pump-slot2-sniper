"""Target table for 30 Nov - 6 Dec (one row per launch of the bot's launch-table universe).
30 Nov-4 Dec: scratch/whale/launch_whale.parquet; 5 Dec: pipeline/launches/2026-12-05.parquet; 6 Dec: data/outcomes.jsonl
(ret/secs/why) + relay CreateEvents (slot, name, creator). dev_sol for 6 Dec is filled later from slot-0 TradeEvents
(mk_dev in pit_bt.py) after checking the definition on 5 Dec.  out: scratch/walletlink/pit/targets_all.parquet"""
import glob, json
import pandas as pd
S = '/root/.hermes/cache/scratch/walletlink/pit'
C = ['mint', 'ts', 'slot', 'trig_slot', 'name', 'symbol', 'creator', 'ret', 'why', 'secs', 'dev_sol', 'day']
A = pd.read_parquet('/root/.hermes/cache/scratch/whale/launch_whale.parquet')[C]
B = pd.read_parquet('/root/aiden-bot/pipeline/launches/2026-12-05.parquet')[C]
O = pd.DataFrame([json.loads(l) for l in open('/root/aiden-bot/data/outcomes.jsonl')])
O = O[O.ts >= 1796515200].drop_duplicates('mint', keep='last')
CR = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/x/CR_2026-12-0[56]_*.parquet')], ignore_index=True).drop_duplicates('mint')
D = O.merge(CR[['mint', 'slot', 'name', 'symbol', 'creator']], on='mint', how='left')
print('6 Dec outcomes', len(O), 'with create event', int(D.slot.notna().sum()))
D = D[D.slot.notna()].copy(); D['slot'] = D.slot.astype('int64'); D['trig_slot'] = D.slot + 2; D['dev_sol'] = float('nan'); D['day'] = '2026-12-06'
T = pd.concat([A, B, D[C]], ignore_index=True).sort_values(['ts', 'slot'], kind='stable').drop_duplicates('mint').reset_index(drop=True)
T['mid'] = range(len(T))
T.to_parquet(f'{S}/targets_all.parquet')
print(T.day.value_counts().sort_index())
