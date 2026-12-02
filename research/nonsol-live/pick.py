import pandas as pd
D = pd.read_parquet('val/all_tab/2026-11-22.parquet')
for q, why in [('TTWofwAge91oFhZs7kpQdyrVRkmevgM88xijGvQFbKo', 'take profit'), ('pumpCmXqMfrsAkQ5r49WcJnRayYRqmXz6ae8H7H9Dfn', 'stop loss')]:
    x = D[(D.quote_mint == q) & (D.why == why) & (D.n_trades > 20)].head(1)
    print(x[['mint', 'ts', 'ret', 'why', 'secs', 'n_trades']].to_string())
