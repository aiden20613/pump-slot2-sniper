import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C='/root/aiden-bot/research/f1fix/cache'
M=pd.read_parquet(f'{C}/meta.parquet',columns=['mint','ts','ret']).drop_duplicates('mint').set_index('mint')
E=np.array([0.0065,0.0155,0.0292,0.0549]); MU=np.array([.5,1,1,1,2]); B=0.06375
days=pd.date_range('2026-10-30','2026-12-02').strftime('%Y-%m-%d')
fig,ax=plt.subplots(figsize=(13,6))
for s in (1,2,3,4):
    x=pd.concat([pd.read_parquet(f'{C}/scores/V1F_s{s}_{d}.parquet') for d in days]).set_index('mint').join(M,how='inner').dropna(subset=['ret']).sort_values('ts')
    k=x[x.s>=0.025]; m=(k.s-0.025).to_numpy(); r=k.ret.to_numpy(); t=pd.to_datetime(k.ts,unit='s')
    for sz,lab,c in ((B*MU[np.searchsorted(E,m,'left')],'tiers 0.5/1/2x (live)','black'),(np.full(len(k),B),'flat 0.0638','tab:blue'),(np.full(len(k),0.0753),'flat 0.0753 (same money)','tab:green')):
        ax.plot(t,np.cumsum(sz*(r+0.006)-0.0006),color=c,lw=1.8 if s==1 else .6,alpha=1 if s==1 else .4,label=lab+' (4 seeds)' if s==1 else None)
for d,tt in (('2026-11-17','TEST'),('2026-11-26','NEW'),('2026-12-02','2 Dec')): ax.axvline(pd.Timestamp(d),color='grey',ls=':'); ax.text(pd.Timestamp(d),0,' '+tt,color='grey')
ax.legend(loc='upper left'); ax.grid(alpha=.3); ax.set_ylabel('cumulative SOL')
ax.set_title('SIMULATED V1F, fixed 0.025 line: tier sizing vs flat sizing (30 Oct -> 2 Dec 17:30)')
plt.tight_layout(); plt.savefig('/root/aiden-bot/research/live/pnl_tiers_vs_flat_v1f.png',dpi=105)
