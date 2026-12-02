import json, os, pandas as pd, numpy as np
S='/root/.hermes/cache/scratch/earlywarn'
T=pd.read_parquet(f'{S}/trades.parquet').set_index('id'); C=pd.read_parquet(f'{S}/curve.parquet',columns=['mint','sig'])
cs=C.groupby('mint').sig.agg(set).to_dict()
TX={}
for l in open(f'{S}/txs.jsonl'):
    r=json.loads(l); TX[r['sig']]=r
rows=[]
for f in os.listdir(f'{S}/sigs'):
    tid=f[:-5]; r=T.loc[tid]; sg=json.load(open(f'{S}/sigs/{f}'))
    cand=[x for x in sg if not x['err'] and x['sig'] not in cs[r.mint] and x['slot']>=r.c_slot]
    pre=[x for x in cand if x['slot']<r.buy_slot]; post=[x for x in cand if x['slot']>=r.buy_slot]
    xpre=sum(1 for x in pre if x['sig'] in TX and TX[x['sig']].get('xf')); 
    rows.append(dict(tid=tid,ret=r.ret,n_sigs=len(sg),pages=1+len(sg)//1000,pre=len(pre),post=len(post),pre_fetched=sum(x['sig'] in TX for x in pre),xpost=sum(1 for x in post if x['sig'] in TX and TX[x['sig']].get('xf'))))
D=pd.DataFrame(rows); D['rug']=D.ret<-0.4
print(D.groupby('rug')[['n_sigs','pages','pre','post','xpost']].describe().T.to_string())
print(D.groupby('rug')[['pre','post','pages']].sum())
