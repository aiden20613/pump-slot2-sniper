import json, collections
c=collections.Counter(); ex={}
for l in open('/root/.hermes/cache/scratch/earlywarn/txs.jsonl'):
    r=json.loads(l)
    k=('pump' if r['pump'] else '-', len(r['xf'])>0, len(r['closes'])>0, len(r['burns'])>0, tuple(p[:6] for p in r['progs']))
    c[k]+=1; ex.setdefault(k,r)
for k,v in c.most_common(): print(v,k)
for k,r in list(ex.items())[:6]: print(json.dumps(r)[:700])
