"""Real live trades (dry=false, probe=false, closed, last row per id) opened 24 Nov 03:46 UTC -> now, + logged rug_p of each F1 pick.
-> scratch/protect/trades.parquet"""
import json, numpy as np, pandas as pd
P = '/root/.hermes/cache/scratch/protect'
T0 = pd.Timestamp('2026-11-24 03:46', tz='UTC').timestamp()
TR = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    r = json.loads(l); TR[r['id']] = r
rows = []
for k, r in TR.items():
    if r.get('dry') is not False or r.get('probe') or r.get('state') != 'closed' or (r.get('opened_at') or 0) < T0: continue
    f = r.get('fill') or {}; s = r.get('sale') or {}
    rows.append(dict(id=k, mint=r['mint'], name=r.get('name'), symbol=r.get('symbol'), creator=r.get('creator'), model=r.get('model'),
                     opened=r.get('opened_at'), closed=r.get('closed_at'), t0=r.get('t0'), c_slot=r.get('c_slot'), size=r.get('size_sol'),
                     net=float(r['chain_net_sol'] if r.get('chain_net_sol') is not None else r.get('net_sol')), ret=r.get('ret'),
                     score=r.get('score'), cutoff=r.get('cutoff'), buy_slot=f.get('slot'), buy_sig=f.get('signature'), tokens=f.get('tokens'),
                     buy_ms=f.get('ms'), sent_ms=(r.get('buy') or {}).get('sent_ms'), sale_slot=s.get('slot'), sale_sig=s.get('signature'),
                     proceeds=s.get('proceeds_sol'), reason=s.get('reason'), tx_costs=r.get('tx_costs')))
T = pd.DataFrame(rows).sort_values('opened').reset_index(drop=True)
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    if '"rug_p"' not in l: continue
    r = json.loads(l)
    if r.get('rug_p') is not None: D[r['mint']] = (r['rug_p'], r.get('rug_model_day'), r.get('at'))
T['rug_p'] = T.mint.map(lambda m: D.get(m, (np.nan,))[0]); T['rug_day'] = T.mint.map(lambda m: D.get(m, (None, None))[1])
T['day'] = pd.to_datetime(T.opened, unit='s', utc=True).dt.strftime('%Y-%m-%d')
T.to_parquet(f'{P}/trades.parquet')
print(len(T), 'trades', T.day.value_counts().sort_index().to_dict())
print('rug_p coverage', T.rug_p.notna().mean(), 'models', T.model.value_counts().to_dict())
print('net', T.net.sum(), 'rugs', (T.ret < -0.4).sum(), 'last opened', pd.Timestamp(T.opened.max(), unit='s'))
