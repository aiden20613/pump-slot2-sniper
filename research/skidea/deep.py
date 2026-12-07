"""I5b DEEP-LOSS model: P(ret < -0.4) ('rug' label of the factory cache = deep loss past the stop), trained nightly on BUSY launches
(s_rsr_sol >= 8) of days < D-1 with EXACTLY the factory detector's inputs (det_prod 'full': FP 81 + FAST 16 + 29 traces + c_w_known +
31 feats2 + V0 score s + margin) and its PARAMS/rounds; predicts every launch of D. Same code path as hotfix/det1202.py (ext cache to
2 Dec 17:30). NO LOOK-AHEAD: training rows are days < D-1 (labels of D-1 not used either, as the detector).
    python deep.py SEED  -> cache/deep/DL_s<seed>.parquet (mint, day, p, rug)
"""
import os, sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/hotfix/ext/fac')
import det_prod as dp  # noqa: E402
H = '/root/aiden-bot/research/hotfix'; EC = f'{H}/ext/cache'; OUT = '/root/aiden-bot/research/skidea/cache/deep'
RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'; F2 = '/root/aiden-bot/research/fac2/cache/scores'
seed = int(sys.argv[1]); os.makedirs(OUT, exist_ok=True)
def v0(d):
    if d <= '2026-11-25': return f'{RW}/F1_s{seed}_{d}.parquet'
    if d <= '2026-11-29': return f'{E3}/STORED_s{seed}_{d}.parquet'
    if d <= '2026-12-01': return f'{F2}/F1_s{seed}_{d}.parquet'
    return f'{H}/cache/scores2/V0_s{seed}_{d}.parquet'
M, Xm, fs, srs = dp.load(EC)
y = M.rug.to_numpy().astype(float); day = M.day.to_numpy(); alld = sorted(set(day))
days = [d for d in alld if d >= '2026-10-30']
Sc = pd.concat([pd.read_parquet(v0(d), columns=['mint', 's', 'cut']) for d in days]).drop_duplicates('mint').set_index('mint').reindex(M.mint)
s = Sc.s.to_numpy(); Xm[:, -2] = s; Xm[:, -1] = s - Sc.cut.to_numpy()
popm = (srs >= 8) & np.isfinite(y)
print('rows', len(M), 'busy', popm.sum(), 'rug rate busy', np.nanmean(y[popm]), flush=True)
out = []
for D in days:
    last = max(x for x in alld if x < D); itr = popm & (day < last)
    m = lgb.train({**dp.PARAMS, 'seed': seed, 'num_threads': 1}, lgb.Dataset(Xm[itr], y[itr], feature_name=fs, free_raw_data=True), num_boost_round=dp.ROUNDS)
    ite = day == D
    out.append(pd.DataFrame({'mint': M.mint[ite].to_numpy(), 'day': D, 'p': m.predict(Xm[ite]), 'rug': y[ite]}))
    print(D, 'train', int(itr.sum()), flush=True)
pd.concat(out).to_parquet(f'{OUT}/DL_s{seed}.parquet'); print('DONE', flush=True)
