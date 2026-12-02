"""Per day: hours whose launches' mean crash30 >= 0.054 and share of launches with crash30 >= 0.054 / 0.04 / 0.07."""
import pandas as pd
X = pd.read_parquet('/root/aiden-bot/research/rugwave/feats.parquet', columns=['ts', 'day', 'crash30', 'recreated'])
X = X[~X.recreated & (X.day >= '2026-10-30')]
X['h'] = X.ts // 3600
H = X.groupby(['day', 'h']).crash30.mean().reset_index()
out = H.groupby('day').agg(hours_ge054=('crash30', lambda c: int((c >= 0.054).sum())), max_hour=('crash30', 'max'))
for th in (0.04, 0.054, 0.07):
    out[f'share_ge{th}'] = X.groupby('day').crash30.apply(lambda c: (c >= th).mean())
out.round(3).to_csv('/root/.hermes/cache/scratch/rugwave/crash_days.csv')
print(out.round(3).to_string())
