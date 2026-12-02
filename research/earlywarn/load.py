import json, pandas as pd
rows={}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    try: r=json.loads(l)
    except: continue
    rows[r['id']]=r
T0=pd.Timestamp('2026-11-24 03:46',tz='UTC').timestamp()
out=[]
for r in rows.values():
    if r.get('dry') or r.get('probe'): continue
    if (r.get('opened_at') or 0)<T0: continue
    f=r.get('fill') or {}; s=r.get('sale') or {}
    out.append(dict(id=r['id'],mint=r['mint'],model=r.get('model'),state=r.get('state'),opened_at=r['opened_at'],t0=r.get('t0'),c_slot=r.get('c_slot'),
      buy_slot=f.get('slot'),sal=f.get('slots_after_launch'),entry=r.get('entry_price'),tokens=r.get('tokens'),size=r.get('size_sol'),tx_costs=r.get('tx_costs'),
      ret=r.get('ret'),net=r.get('net_sol'),sale_slot=s.get('slot'),sale_reason=s.get('reason'),sale_price=s.get('price'),proceeds=s.get('proceeds_sol'),creator=r.get('creator'),closed_at=r.get('closed_at'),tp=r.get('token_program')))
D=pd.DataFrame(out)
print(len(D), D.state.value_counts().to_dict())
print(D.describe().T)
print(D.sale_reason.value_counts())
print(D[D.buy_slot.isna()].state.value_counts())
D.to_parquet('/root/.hermes/cache/scratch/earlywarn/trades.parquet')
