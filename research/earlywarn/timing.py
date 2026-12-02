import json, numpy as np, pandas as pd
S='/root/.hermes/cache/scratch/earlywarn'
T=pd.read_parquet(f'{S}/trades.parquet'); T=T[T.state=='closed']
C=pd.read_parquet(f'{S}/curve.parquet',columns=['mint','slot','recv','c_slot'])
J={}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    j=json.loads(l); J[j['id']]=j
first=C.groupby(['mint','slot']).recv.min().reset_index()
rows=[]
for r in T.itertuples():
    j=J[r.id]; b=j.get('buy') or {}
    f=first[first.mint==r.mint].set_index('slot').recv
    t0=f.get(r.c_slot); t1=f.get(r.c_slot+1)
    sent=b.get('sent_ms')
    rows.append(dict(sent_after_create_ms=(sent-t0/1e3) if (t0 and sent) else np.nan, s1_after_create_ms=(t1-t0)/1e3 if (t0 and t1) else np.nan,
                     decided=j.get('decided_slot',np.nan)-r.c_slot, buy=r.buy_slot-r.c_slot))
D=pd.DataFrame(rows)
print(D.describe(percentiles=[.1,.5,.9]).T.to_string())
# slot pace: per mint, (recv last - recv first)/(slot span) over trades
g=first.groupby('mint').agg(s0=('slot','min'),s1=('slot','max'),t0=('recv','min'),t1=('recv','max'))
g=g[g.s1-g.s0>50]; print('ms per slot', ((g.t1-g.t0)/1e3/(g.s1-g.s0)).median())
