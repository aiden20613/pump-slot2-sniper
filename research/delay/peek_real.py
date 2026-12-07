import json, collections, pandas as pd
t24 = 1795478400
rows = []
with open('/root/aiden-bot/data-live/trades.jsonl') as fh:
    for line in fh:
        d = json.loads(line)
        if d.get('t0', 0) < t24: continue
        f = d.get('fill') or {}; s = d.get('sale') or {}
        rows.append(dict(mint=d['mint'], id=d.get('id'), t0=d['t0'], dry=d.get('dry'), probe=d.get('probe'), fh=f.get('hypothetical'),
                         sh=s.get('hypothetical'), size=d.get('size_sol'), net=d.get('net_sol'), state=d.get('state'), model=d.get('model'),
                         sig=f.get('signature'), leg=(d.get('stack') or {}).get('leg'), reason=s.get('reason'), ret=d.get('ret'),
                         sal=f.get('slots_after_launch')))
X = pd.DataFrame(rows)
X['day'] = pd.to_datetime(X.t0, unit='s').dt.strftime('%m-%d')
print(len(X), X.id.nunique(), X.mint.nunique())
for c in ('dry', 'probe', 'fh', 'sh', 'state', 'model', 'leg'): print(c, X[c].value_counts(dropna=False).to_dict())
print(X.groupby('day').agg(n=('mint', 'size'), mints=('mint', 'nunique'), net=('net', 'sum'), size=('size', 'mean')).round(3))
print(X.sal.describe())
print(X[X.duplicated('id', keep=False)].sort_values('id').head(6).T)
