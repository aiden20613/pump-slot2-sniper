import pandas as pd, glob
for f in ['/root/aiden-bot/research/f1fix/cache/scores/V1F_s1_2026-12-02.parquet','/root/aiden-bot/research/rugwave/scores/F1_s1_2026-11-20.parquet','/root/aiden-bot/research/f1fix/cache/targets.parquet','/root/aiden-bot/research/f1fix/cache/meta.parquet']:
    D=pd.read_parquet(f); print(f, D.shape); print(D.head(2).T.head(40))
L=pd.read_parquet('/root/aiden-bot/research/f1fix/legs_final.parquet'); print(L.groupby(['var','seed']).size()); print(L.head())
print(sorted(set(f.split('/')[-1].split('_')[0] for f in glob.glob('/root/aiden-bot/research/f1fix/cache/scores/*'))))
