"""Overlap of V1F vs live F1 (V0) picks, seed 1 (production-like), 26 Nov -> 2 Dec, plus how each group did (ret under +30/-20/120 s)."""
import json, glob, pandas as pd, numpy as np
C = '/root/aiden-bot/research/f1fix/cache/scores'
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= 1796083200: O[o['mint']] = o['ret']
import sys; sys.argv=['x']
exec(open('/root/aiden-bot/research/f1fix/eval.py').read().split('def stored')[0].split('TAG =')[0])
M = pd.read_parquet('/root/aiden-bot/research/f1fix/cache/meta.parquet', columns=['mint','ret']).drop_duplicates('mint').set_index('mint').ret.to_dict()
def V0(d):
    if d <= '2026-11-25': return f'{RW}/F1_s1_{d}.parquet'
    if d <= '2026-11-29': return f'{E3}/STORED_s1_{d}.parquet'
    if d <= '2026-12-01': return f'{F2}/F1_s1_{d}.parquet'
    return f'{C}/scores/V0_s1_{d}.parquet'
rows = []; TI = []
for d in pd.date_range('2026-11-26', '2026-12-02').strftime('%Y-%m-%d'):
    a = pd.read_parquet(V0(d)); b = pd.read_parquet(f'{C}/scores/V1F_s1_{d}.parquet')
    pa = set(a.mint[a.s >= a.cut]); pb = set(b.mint[b.s >= b.cut])
    f = f'/root/aiden-bot/pipeline/launches/{d}.parquet'
    R = M
    g = lambda S: [R[m] for m in S if m in R and R[m] == R[m]]
    E=[0.0065,0.0155,0.0292,0.0549]; MU=[.5,1,1,1,2]
    for nm,X,P in (('F1',a,pa),('V1F',b,pb)):
        m=(X.s-X.cut)[X.s>=X.cut].to_numpy(); t=np.searchsorted(E,m,'left')
        TI.append(dict(day=d[5:],model=nm,n=len(m),x05=(t==0).mean()*100,x1=((t>=1)&(t<=3)).mean()*100,x2=(t==4).mean()*100,avg_size=np.mean([0.0425*MU[i] for i in t])))
    for lab, S in (('both', pa & pb), ('only F1', pa - pb), ('only V1F', pb - pa)):
        r = np.array(g(S)); rows.append(dict(day=d[5:], grp=lab, n=len(S), res=len(r), avg=r.mean() * 100 if len(r) else np.nan, rug=(r < -.4).mean() * 100 if len(r) else np.nan))
D = pd.DataFrame(rows)
print('per day: picks both / only F1 / only V1F, overlap = both / F1 picks')
for d, g in D.groupby('day'):
    x = g.set_index('grp')
    print(d, int(x.n['both']), int(x.n['only F1']), int(x.n['only V1F']), f"overlap {x.n['both']/(x.n['both']+x.n['only F1'])*100:.0f}%")
t = D.groupby('grp').apply(lambda g: pd.Series(dict(n=g.n.sum(), avg=np.average(g.avg.fillna(0), weights=g.res), rug=np.average(g.rug.fillna(0), weights=g.res))))
print(t.round(1))

T=pd.DataFrame(TI); print(T.groupby('model')[['x05','x1','x2','avg_size']].mean().round(3))
