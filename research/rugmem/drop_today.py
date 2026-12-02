# Today's drop: what would rug memory (A10 approx) vs the weather pause (crash30 >= 0.054 at decision) have saved?
import json, pandas as pd, numpy as np
exec(open('/root/aiden-bot/research/rugmem/c10_live.py').read().split("def stats(d):")[0])
dec = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    try: d = json.loads(l)
    except Exception: continue
    if d.get('mint'): dec[d['mint']] = d.get('crash30')
L['c30'] = L.mint.map(dec)
et = pd.to_datetime(L.ts, unit='s', utc=True).dt.tz_convert('America/New_York')
L['et'] = et.dt.strftime('%m-%d %H:%M')
c = L.net.cumsum(); pk = c.cummax()
# the recent drop = from today's peak (ET) to now
today = L[et.dt.strftime('%m-%d') == et.iloc[-1].strftime('%m-%d')]
cc = today.net.cumsum(); ipk = cc.idxmax()
D = today.loc[ipk + 1:] if ipk + 1 in today.index else today.iloc[0:0]
print(f'today ET: {len(today)} trades {today.net.sum():+.3f}; drop from today\'s peak at {L.loc[ipk, "et"]} ET: {len(D)} trades {D.net.sum():+.3f} SOL, rugs {int((D.ret < -0.4).sum())} = {D[D.ret < -0.4].net.sum():+.3f}')
for lab, m in (('rug memory (own-rug A10)', D.skip), ('weather pause (crash30 >= 5.4%)', D.c30 >= 0.054), ('both', D.skip | (D.c30 >= 0.054))):
    k = D[~m]
    print(f'  {lab:34s} skips {int(m.sum()):3d} trades ({int((m & (D.ret < -0.4)).sum())} rugs) -> drop {k.net.sum():+.3f} instead of {D.net.sum():+.3f}')
print('crash30 at those decisions: median', round(D.c30.median() * 100, 1), '% ; share >= 5.4%:', round((D.c30 >= 0.054).mean() * 100), '%')
names = D[D.ret < -0.4].name.value_counts()
print('rug names in the drop: distinct', len(names), '| repeated (>=2):', int((names >= 2).sum()), names.head(8).to_dict())
