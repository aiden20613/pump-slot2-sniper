"""Trainer parity: models-live/f1fix (model day LAST) scoring the research's own 2 Dec rows vs research V1F seed-1 scores."""
import json, sys
import numpy as np, pandas as pd, lightgbm as lgb
D = sys.argv[1] if len(sys.argv) > 1 else '2026-12-02'; MD = sys.argv[2] if len(sys.argv) > 2 else '/root/aiden-bot/models-live'
R = '/root/aiden-bot/research/f1fix/cache'
j = json.load(open(f'{MD}/f1fix.json')); m = lgb.Booster(model_file=f'{MD}/f1fix.txt')
C = json.load(open(f'{R}/cols.json')); fs = C['FP'] + C['FAST'] + C['NEW'] + C['F2']; assert fs == j['features']
M = pd.read_parquet(f'{R}/meta.parquet', columns=['mint', 'day']); X = np.load(f'{R}/X.npy', mmap_mode='r')
ix = np.nonzero(M.day.to_numpy() == D)[0]
s = m.predict(np.asarray(X[ix]))
B = pd.read_parquet(f'{R}/scores/V1F_s1_{D}.parquet')
assert (B.mint.to_numpy() == M.mint.to_numpy()[ix]).all()
pa, pb = s >= j['cutoff'], B.s.to_numpy() >= B.cut.iloc[0]
print(f'{D}: {len(ix)} research rows; trainer model day {j["model_day"]}: max|ds| {np.abs(s - B.s.to_numpy()).max():.3e}, median |ds| {np.median(np.abs(s - B.s.to_numpy())):.2e}, '
      f'cut {j["cutoff"]:.6f} vs research {B.cut.iloc[0]:.6f}, cut99 {j["cutoff_q99"]:.6f} vs {B.cut99.iloc[0]:.6f}; picks trainer {pa.sum()} research {pb.sum()} '
      f'both {(pa & pb).sum()}, same decision {(pa == pb).mean()*100:.2f}%')
