import json, os, numpy as np, pandas as pd
S='/root/.hermes/cache/scratch/earlywarn'
E=pd.read_parquet(f'{S}/events.parquet'); E=E[E.complete]
TX={}
for fx in ('txs.jsonl','txs2.jsonl'):
    if os.path.exists(f'{S}/{fx}'):
        for l in open(f'{S}/{fx}'):
            r=json.loads(l); TX[r['sig']]=r
rows=[]
for e in E.itertuples():
    sg=json.load(open(f'{S}/sigs/{e.id}.json'))
    mx=0; n=0; nrecv=set(); fs=None
    for x in sg:
        t=TX.get(x['sig'])
        if not t or 'xf' not in t or x['slot']>=e.buy_slot or t['pump']: continue
        for f in t['xf']:
            if f['src_own']!=f['dst_own'] and f['amt']>0: mx=max(mx,f['amt']); n+=1; nrecv.add(f['dst_own']); fs=x['slot'] if fs is None else min(fs,x['slot'])
    rows.append(dict(cls=e.cls,mx=mx/1e13,n=n,nrecv=len(nrecv),rel=e.buy_slot-e.c_slot,first=(fs-e.c_slot) if fs is not None else None))
D=pd.DataFrame(rows); D=D[D.n>0]
D['b']=pd.cut(D.mx,[0,0.25,0.5,0.75,1,1.5,2,100])
print(pd.crosstab(D.b,D.cls)); print(D.groupby('cls')[['n','nrecv']].median())
print(pd.crosstab(pd.cut(D.nrecv,[0,1,3,6,10,100]),D.cls))

print(pd.crosstab(D['first'],D.cls)); print(pd.crosstab(D.rel,D.cls))
