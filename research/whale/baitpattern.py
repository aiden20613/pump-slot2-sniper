"""Did the 'bait whale' pattern (one whale, then many copies of the same creator-buy group, all losing) happen in the
backtest? Groups = creator-buy key (dev4) per day, using the bot's actual backtest buys (dev N1 M60, max 5 open, 0.03)."""
import collections, numpy as np, pandas as pd
S='/root/.hermes/cache/scratch/whale'
T=pd.read_parquet(f'{S}/launch_whale.parquet'); T['dev4']=T.dev_sol.round(4)
T=T.sort_values('ts',kind='stable').reset_index(drop=True)
ts=T.ts.values; keys=T.dev4.values; wets=T.w_ets.values; hold=T.secs.fillna(120).values; ret=T.ret.values
idx=collections.defaultdict(list); sel=[]; trig={}
for i in range(len(T)):
    k=keys[i]
    if isinstance(k,float) and (np.isnan(k) or k==0): continue
    prev=[j for j in idx[k] if ts[j]>=ts[i]-3600]
    w=[j for j in prev if wets[j]==wets[j] and wets[j]<=ts[i]]
    if w: sel.append(i); trig[i]=w[-1]
    idx[k].append(i)
open_=[]; out=[]
for i in sel:
    open_=[e for e in open_ if e>ts[i]]
    if len(open_)>=5: continue
    open_.append(ts[i]+hold[i]); out.append(i)
B=T.loc[out,['ts','day','name','dev4','ret','whale','w_user']].copy()
B['pnl']=0.03*(B.ret+0.006)-0.0006
B['trig_whale']=[T.w_user.values[trig[i]] for i in out]
B['win']=B.ret>0; B['hit']=B.whale
G=B.groupby(['day','dev4']).agg(buys=('pnl','size'),wins=('win','sum'),whale_hits=('hit','sum'),pnl=('pnl','sum'),
    name=('name',lambda x:collections.Counter(x).most_common(1)[0][0][:22]),whales=('trig_whale',lambda x:','.join(sorted({w[:6] for w in x}))),
    t0=('ts','min'),t1=('ts','max')).reset_index()
G['mins']=((G.t1-G.t0)/60).round(0)
bait=G[(G.buys>=10)&(G.whale_hits==0)]
print(f'groups (day x creator buy) bought: {len(G)}; with >=10 buys: {(G.buys>=10).sum()}; of those with 0 whale hits (bait pattern): {len(bait)}')
print(f'bait-pattern groups: {int(bait.buys.sum())} buys, P&L {bait.pnl.sum():+.2f} SOL at 0.03 (all groups: {G.pnl.sum():+.2f})')
print('\nworst bait-pattern groups:')
print(bait.sort_values('pnl').head(12)[['day','name','dev4','buys','wins','pnl','mins','whales']].to_string(index=False))
print('\nper day: bait-pattern loss vs whole day')
d=pd.DataFrame({'bait_buys':bait.groupby('day').buys.sum(),'bait_pnl':bait.groupby('day').pnl.sum(),'day_pnl':G.groupby('day').pnl.sum()}).fillna(0)
print(d.round(2).to_string())
big=G[G.buys>=10].sort_values('pnl',ascending=False).head(6)
print('\nfor comparison, best big groups:'); print(big[['day','name','dev4','buys','wins','whale_hits','pnl','whales']].to_string(index=False))
