import sys, json, time, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/rugstudy'); import hel
C = pd.read_parquet('/root/.hermes/cache/scratch/rugstudy/coins.parquet')
r = C[C.rug & C.top10].iloc[3]; m = r.mint
print('mint', m, r['name'], 'ret', r.ret, 'secs', r.secs, 'ts', r.ts)
t = time.time(); x = hel.enh(f'/v0/addresses/{m}/transactions', {'limit': 100, 'sort-order': 'asc'}, cache=False); dt = time.time() - t
print('enh asc', dt, type(x), (len(x) if isinstance(x, list) else str(x)[:300]))
if isinstance(x, list) and x:
    print('first ts', x[0].get('timestamp') - r.ts, 'last ts', x[-1].get('timestamp') - r.ts, 'types', pd.Series([y.get('type') for y in x]).value_counts().to_dict())
    print('keys', list(x[0].keys()))
    tt = [y for y in x if y.get('type') == 'TRANSFER'][:2]
    print(json.dumps(tt)[:2500])
t = time.time(); y = hel.enh(f'/v0/addresses/{m}/transactions', {'limit': 100, 'type': 'TRANSFER', 'sort-order': 'asc'}, cache=False); print('transfer-only', time.time() - t, len(y) if isinstance(y, list) else str(y)[:300])
if isinstance(y, list) and y: print('tr ts', [z['timestamp'] - r.ts for z in y][:30])
t = time.time(); s = hel.rpc('getSignaturesForAddress', [m, {'limit': 1000}], cache=False); print('sigs', time.time() - t, len(s))
print(hel.ST['calls'], hel.ST['r429'], hel.ST['err'])
