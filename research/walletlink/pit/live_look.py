"""Quick look at the live whale bot's trades file (read-only)."""
import json, pandas as pd
R = {}
for l in open('/root/aiden-bot/data-live-whale/trades.jsonl'):
    r = json.loads(l); R[r['id']] = r
L = pd.DataFrame(R.values())
print(len(L), L.dry.value_counts().to_dict(), L.probe.value_counts(dropna=False).to_dict(), L.state.value_counts().to_dict())
print(L.rule.value_counts().to_dict(), L.model.value_counts().to_dict())
L['t'] = pd.to_datetime(L.opened_at, unit='s')
x = L[(L.dry == False) & (L.probe != True)]
print(x.groupby(['rule', 'state']).t.agg(['min', 'max', 'size']))
print(x.size_sol.value_counts().to_dict())
print('chain_net null', int(x.chain_net_sol.isna().sum()), 'net null', int(x.net_sol.isna().sum()), 'chain_complete', x.chain_complete.value_counts(dropna=False).to_dict())
e = x.buy_errors.astype(str)
print('rows with buy_errors', int((e != '[]').sum()))
print(x[e != '[]'][['t', 'state', 'net_sol', 'chain_net_sol', 'fill']].head(5).to_string()[:1500])
print(x.columns.tolist())
