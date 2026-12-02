import pandas as pd, pyarrow.parquet as pq, glob
for f in ['/root/.hermes/cache/scratch/pf/early_buyers.parquet', '/root/.hermes/cache/scratch/pf/launches.parquet',
          '/root/aiden-bot/pipeline/launches/2026-11-25.parquet', '/root/aiden-bot/research/rugwave/feats.parquet',
          '/root/aiden-bot/research/rugwave/scores/F1_s1_2026-11-25.parquet']:
    m = pq.ParquetFile(f)
    print(f, m.metadata.num_rows); print(list(m.schema_arrow.names))
E = pd.read_parquet('/root/.hermes/cache/scratch/pf/early_buyers.parquet')
print(E.head(10).to_string()); print(E.dtypes)
L = pd.read_parquet('/root/aiden-bot/pipeline/launches/2026-11-25.parquet')
print(L.iloc[0].to_string()[:6000])
