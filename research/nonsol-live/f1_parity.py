"""Check that this harness's SOL training = the live learner: seed 1, LAST = 2026-11-24 -> cutoff must equal
models-live/f1.json (trained by learner/f1_daily.py at 00:42 UTC on 11-25)."""
import glob, json, os
import numpy as np, pandas as pd, lightgbm as lgb
R = '/root/aiden-bot/research/nonsol-live'
M = json.load(open('/root/aiden-bot/models-live/f1.json'))
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
assert M['features'] == FP + FAST
P = pd.concat([pd.read_parquet(f, columns=['mint', 'day', 'gap', 'ret'] + FP) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
               if os.path.basename(f)[:10] <= '2026-11-24'], ignore_index=True)
dup = P.mint.duplicated(keep='first'); recre = P.mint.duplicated(keep=False) & ~dup
P = P[~dup].reset_index(drop=True); recre = recre[~dup].reset_index(drop=True)
X = pd.read_parquet(f'{R}/sol_fast.parquet'); X = X[~X.recreated].drop(columns=['recreated', 'day'])
P = P.merge(X, on='mint', how='left', validate='1:1')
ok = (~P.gap.fillna(False) & ~recre & P.ret.notna()).to_numpy()
P['y'] = P.ret.clip(-1, 1)
fs = FP + FAST
tr, cu = P[ok & (P.day < '2026-11-24').to_numpy()], P[ok & (P.day == '2026-11-24').to_numpy()]
m = lgb.train({**M['params'], 'num_boost_round': 300}, lgb.Dataset(tr[fs], tr.y), num_boost_round=300)
s = m.predict(cu[fs])
c, c99 = float(np.quantile(s, 0.98)), float(np.quantile(s, 0.99))
live = lgb.Booster(model_file='/root/aiden-bot/models-live/f1.txt')
sl = live.predict(cu[fs])
txt = (f'train rows {len(tr)} (live {M["train_rows"]}), cutoff rows {len(cu)} (live {M["cutoff_rows"]})\n'
       f'cutoff q98 {c!r} live {M["cutoff"]!r} equal={c == M["cutoff"]}; q99 {c99!r} live {M["cutoff_q99"]!r} equal={c99 == M["cutoff_q99"]}\n'
       f'scores vs the installed models-live/f1.txt on 11-24 rows: max abs diff {np.abs(s - sl).max():.3g}\n')
print(txt); open(f'{R}/val/f1_parity.txt', 'w').write(txt)
