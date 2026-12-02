import json, pandas as pd, rpc
D=pd.read_parquet('/root/.hermes/cache/scratch/earlywarn/trades.parquet'); D=D[D.state=='closed']
import random
for r in D.sample(3,random_state=1).itertuples():
    t=[l for l in open('/root/aiden-bot/data-live/trades.jsonl') if r.id in l][-1]; j=json.loads(t)
    sale=j['sale']['signature']
    s=rpc.call('getSignaturesForAddress',[r.mint,{'limit':1000,'before':sale}])
    sl=[x['slot'] for x in s]
    print(r.mint, r.ret, len(s), 'c_slot',r.c_slot,'buy',r.buy_slot,'sale',r.sale_slot,'min slot',min(sl),'max',max(sl), 'err', sum(1 for x in s if x['err']))
print(rpc.STATE['calls'])
rpc._save()
