import json, pandas as pd, os
S='/root/.hermes/cache/scratch/earlywarn'
W=pd.read_parquet('/root/.hermes/cache/scratch/groups/coin_wallets.parquet')
T=pd.DataFrame([json.loads(l) for l in open('/root/.hermes/cache/scratch/groups/trace.jsonl')])
print(T.columns.tolist()); print(T[T.kind=='seller'].head(3).T)
E=pd.read_parquet(f'{S}/events.parquet'); ok=E[E.complete&(E.cls=='rug')]
C=pd.read_parquet(f'{S}/curve.parquet')
TX=[json.loads(l) for l in open(f'{S}/txs.jsonl')]
for r in ok.head(12).itertuples():
    nb=W[(W.mint==r.mint)&(W.role=='seller:never_bought')]
    g=C[C.mint==r.mint]
    recv=set(f['dst_own'] for t in TX if t['mint']==r.mint for f in t.get('xf',[]))
    for w in nb.wallet:
        s=g[(g.user==w)&(g.isb==0)]
        print(r.id, r.mint[:6], 'buy',r.buy_slot,'sale',r.sale_slot,'nb seller',w[:6],'first sell slot',s.slot.min(),'sol',round(s.sol.sum()/1e9,2),'in our xfers',w in recv)
