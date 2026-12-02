import pandas as pd, json
S = '/root/.hermes/cache/scratch/groups'
T = pd.DataFrame([json.loads(l) for l in open(f'{S}/trace.jsonl')])
C = pd.read_parquet(f'{S}/coins.parquet')
T = T.merge(C[['mint', 'cls']], on='mint', how='left')
for k, g in T.groupby(['kind', 'cls']):
    print(k, len(g), 'funder found', g.funder.notna().mean().round(2), 'fund_dt med', g.fund_dt.median(), 'q<=10s', (g.fund_dt <= 10).mean().round(2),
          'fund_sol med', g.fund_sol.median(), 'tok_from', g.tok_from.notna().mean().round(2) if 'tok_from' in g else None,
          'sent_to', g.sent_to.notna().mean().round(2), 'n_before<15', (g.n_sigs < 15).mean().round(2))
for col in ['funder', 'tok_from', 'sent_to']:
    v = T[col].value_counts(); print(col, 'distinct', len(v), 'top', v.head(8).to_dict())
