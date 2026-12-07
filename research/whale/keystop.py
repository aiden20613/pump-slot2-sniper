"""Backtest: whale rule dev N1 M60 + 'stop a creator-buy group after its last K bought copies all lost' (point-in-time:
only copies already closed before the new buy count), max 5 open, 0.03 SOL."""
import collections, numpy as np, pandas as pd
S='/root/.hermes/cache/scratch/whale'
T=pd.read_parquet(f'{S}/launch_whale.parquet'); T['dev4']=T.dev_sol.round(4)
T=T.sort_values('ts',kind='stable').reset_index(drop=True)
ts=T.ts.values; keys=T.dev4.values; wets=T.w_ets.values; hold=T.secs.fillna(120).values; ret=T.ret.values
idx=collections.defaultdict(list); sel=[]
for i in range(len(T)):
    k=keys[i]
    if isinstance(k,float) and (np.isnan(k) or k==0): continue
    prev=[j for j in idx[k] if ts[j]>=ts[i]-3600]
    if prev and any(wets[j]==wets[j] and wets[j]<=ts[i] for j in prev): sel.append(i)
    idx[k].append(i)
def run(K):
    open_=[]; mine=collections.defaultdict(list); out=[]
    for i in sel:
        if K:
            done=[j for j in mine[keys[i]] if ts[j]+2+hold[j]<=ts[i]][-K:]
            if len(done)==K and all(ret[j]<=0 for j in done): continue
        open_=[e for e in open_ if e>ts[i]]
        if len(open_)>=5: continue
        open_.append(ts[i]+hold[i]); out.append(i); mine[keys[i]].append(i)
    p=0.03*(ret[out]+0.006)-0.0006; c=np.cumsum(p); dd=float(np.max(np.maximum.accumulate(np.r_[0,c])[1:]-c))
    byd=pd.Series(p).groupby(T.day.values[out]).sum()
    return len(out),p.sum(),dd,' '.join(f'{d[5:]} {v:+.2f}' for d,v in byd.items())
for K in (0,2,3,4,5,8):
    n,s,dd,byd=run(K); print(f"{'no group stop' if K==0 else f'stop after {K} losses in a row':30s} buys {n:5d}  P&L {s:+.2f}  drop {dd:.2f}  | {byd}")
