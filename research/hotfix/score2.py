"""Rescore 2 Dec on the EXTENDED cache (ext/, launches to 17:30 UTC) with every saved 2 Dec model (cache/models/<VAR>_s<k>_2026-12-02.txt).
The cutoff stays the one from 1 Dec scores (stored in cache/scores/<VAR>_s<k>_2026-12-02.parquet / f1fix scores for the plain
baselines). Check: rows <= 12:57 must equal the 12:57 cache scores (same model, same inputs).
-> cache/scores2/<VAR>_s<k>_2026-12-02.parquet (mint, day, s, cut, cut99)
"""
import glob, json, os, numpy as np, pandas as pd, lightgbm as lgb
H = '/root/aiden-bot/research/hotfix'; EC = f'{H}/ext/cache'
C = json.load(open(f'{EC}/cols.json')); ALL = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
Mk = pd.read_parquet(f'{EC}/meta.parquet', columns=['mint', 'day']); ix = np.nonzero(Mk.day.to_numpy() == '2026-12-02')[0]
X = np.asarray(np.load(f'{EC}/X.npy', mmap_mode='r')[ix[0]:ix[-1] + 1]); assert len(X) == len(ix)
mint = Mk.mint.to_numpy()[ix]
os.makedirs(f'{H}/cache/scores2', exist_ok=True)
for f in sorted(glob.glob(f'{H}/cache/models/*_2026-12-02.txt')):
    tag = os.path.basename(f)[:-4]; out = f'{H}/cache/scores2/{tag}.parquet'
    if os.path.exists(out): continue
    m = lgb.Booster(model_file=f); fs = m.feature_name()
    s = m.predict(X[:, [ALL.index(c) for c in fs]])
    old = pd.read_parquet(f'{H}/cache/scores/{tag}.parquet')
    j = pd.DataFrame({'mint': mint, 's': s}).merge(old[['mint', 's']], on='mint')
    D = pd.DataFrame({'mint': mint, 'day': '2026-12-02', 's': s, 'cut': old.cut.iloc[0], 'cut99': old.cut99.iloc[0]})
    D.to_parquet(out)
    print(f'{tag}: {len(D)} rows (12:57 cache {len(old)}, common {len(j)}), max |ds| on common {np.abs(j.s_x - j.s_y).max():.2e}, '
          f'picks {(D.s >= D.cut).sum()}', flush=True)
