"""What V1F would have done (dry) since 5 Dec from f1-replay scores (scratch/v1fdry/r.jsonl) + data/outcomes.jsonl,
live rule: tiers x0.0425 by margin, max 5 open, +30/-20/120 s."""
import json,time,numpy as np,collections
O={}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o=json.loads(l)
    if o['ts']>=1796428800-300: O[o['mint']]=o
R=[json.loads(l) for l in open('/root/.hermes/cache/scratch/v1fdry/r.jsonl')]
E=[0.0065,0.0155,0.0292,0.0549]; MU=[.5,1,1,1,2]
def go(a,b,cut,lab):
    ev=[];open_=[];miss=0
    for r in sorted(R,key=lambda r:r['t0']):
        if not(a<=r['t0']<b): continue
        s=(r.get('f1fix') or {}).get('s')
        if s is None or s<cut: continue
        o=O.get(r['mint'])
        if o is None: miss+=1; continue
        open_=[e for e in open_ if e>r['t0']]
        if len(open_)>=5: continue
        open_.append(r['t0']+2+(o.get('secs') or 120))
        sz=0.0425*MU[int(np.searchsorted(E,s-cut,'left'))]
        ev.append((r['t0'],sz*(o['ret']+0.006)-0.0006,o['ret'],r.get('name') or o.get('name')))
    v=np.array([e[1] for e in ev]); c=np.cumsum(v); dd=float((c-np.maximum.accumulate(np.maximum(c,0))).min()) if len(c) else 0
    rets=np.array([e[2] for e in ev])
    print(f'{lab}: buys {len(ev)} wins {(rets>0).sum()} rugs {(rets<-.4).sum()} net {v.sum():+.3f} worst drop {dd:+.3f} (no outcome yet {miss})')
    h=collections.defaultdict(float)
    for e in ev: h[time.strftime('%H',time.gmtime(e[0]))]+=e[1]
    print('  by hour',' '.join(f'{k}:{x:+.2f}' for k,x in sorted(h.items())))
go(1796428800,1796515200,0.0080,'5 Dec all day')
go(1796462633,1796515200,0.0080,'5 Dec from 09:23')
go(1796515200,2e9,-0.004058,'6 Dec 00:00->now')
print('outcomes up to',time.strftime('%m-%d %H:%M',time.gmtime(max(o['ts'] for o in O.values()))))
print('names keys sample', [k for k in R[0].keys()][:30])
