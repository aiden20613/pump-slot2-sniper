import json, pandas as pd, glob
rows = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    r = json.loads(l)
    if r.get('dry') or r.get('probe'): continue
    rows[r['id']] = r
T0 = pd.Timestamp('2026-11-24 03:46', tz='UTC').timestamp()
out = []
for r in rows.values():
    if r.get('state') != 'closed' or r.get('ret') is None: continue
    if (r.get('t0') or 0) < T0: continue
    out.append(dict(id=r['id'], mint=r['mint'], t0=r['t0'], c_slot=r['c_slot'], name=r.get('name'), symbol=r.get('symbol'),
        creator=r.get('creator'), ret=r['ret'], net_sol=r.get('net_sol'), size=r.get('size_sol'), score=r.get('score'), cutoff=r.get('cutoff'),
        secs=(r['sale']['ms']/1000 - r['t0']) if r.get('sale') and r['sale'].get('ms') else None, reason=(r.get('sale') or {}).get('reason'),
        model=r.get('model'), fill_slot=(r.get('fill') or {}).get('slots_after_launch'), opened=r.get('opened_at'), sale_slot=(r.get('sale') or {}).get('slot'), entry_slot=(r.get('fill') or {}).get('slot')))
D = pd.DataFrame(out)
D['cls'] = 'flat'; D.loc[D.ret < -0.4, 'cls'] = 'rug'; D.loc[D.ret > 0, 'cls'] = 'win'
print(len(D), D.cls.value_counts().to_dict(), D.groupby('cls').net_sol.sum().round(3).to_dict(), pd.to_datetime(D.t0.max(), unit='s'))
print(D.model.value_counts().to_dict(), D.mint.duplicated().sum())
D.to_parquet('/root/.hermes/cache/scratch/groups/our.parquet')
