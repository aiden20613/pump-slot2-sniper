"""Factory detector P (busy_full, = production det_prod.py / fac2 OLD) for EVERY 2 Dec launch of the extended cache (to 17:30 UTC).
Model for trading day 2 Dec: trained on busy launches of days < 1 Dec (det.py convention), s/margin input = old F1 (V0) walk-forward
of the same seed (stored files <= 1 Dec as fac2; 2 Dec from hotfix rescoring of the saved V0 2 Dec model on the extended cache).
Parity (seed 1 only, PAR=1): also trains the 1 Dec model and compares its 1 Dec P with fac2/cache/det/OLD_s1.
    python det1202.py SEED   -> cache/det/OLD_s<seed>_1202.parquet (mint, day, p)
"""
import os, sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/hotfix/ext/fac')
import det_prod as dp  # noqa: E402  (load() = det.py load verbatim; ext copy -> ext launch tables)
H = '/root/aiden-bot/research/hotfix'; EC = f'{H}/ext/cache'
RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'; F2 = '/root/aiden-bot/research/fac2/cache/scores'
seed = int(sys.argv[1])
def v0(d):
    if d <= '2026-11-25': return f'{RW}/F1_s{seed}_{d}.parquet'
    if d <= '2026-11-29': return f'{E3}/STORED_s{seed}_{d}.parquet'
    if d <= '2026-12-01': return f'{F2}/F1_s{seed}_{d}.parquet'
    return f'{H}/cache/scores2/V0_s{seed}_{d}.parquet'
M, Xm, fs, srs = dp.load(EC)
y = M.fac.to_numpy(); day = M.day.to_numpy(); alld = sorted(set(day))
days = [d for d in alld if d >= '2026-10-30']
Sc = pd.concat([pd.read_parquet(v0(d), columns=['mint', 's', 'cut']) for d in days]).drop_duplicates('mint').set_index('mint').reindex(M.mint)
s = Sc.s.to_numpy(); Xm[:, -2] = s; Xm[:, -1] = s - Sc.cut.to_numpy()
popm = srs >= 8
out = []
for D in (['2026-12-01'] if os.environ.get('PAR') else []) + ['2026-12-02']:
    last = max(x for x in alld if x < D); itr = popm & (day < last)
    m = lgb.train({**dp.PARAMS, 'seed': seed}, lgb.Dataset(Xm[itr], y[itr], feature_name=fs, free_raw_data=True), num_boost_round=dp.ROUNDS)
    ite = day == D
    T = pd.DataFrame({'mint': M.mint[ite].to_numpy(), 'day': D, 'p': m.predict(Xm[ite]), 'fac': y[ite]})
    if D == '2026-12-01':
        O = pd.read_parquet('/root/aiden-bot/research/fac2/cache/det/OLD_s1.parquet').drop_duplicates('mint').set_index('mint').p
        j = T.set_index('mint').p.to_frame().join(O.rename('o'), how='inner')
        print(f'parity 1 Dec vs fac2 OLD_s1: {len(j)} common, max |dP| {np.abs(j.p - j.o).max():.2e}', flush=True)
    else: out.append(T)
os.makedirs(f'{H}/cache/det', exist_ok=True)
T = out[0]; T.to_parquet(f'{H}/cache/det/OLD_s{seed}_1202.parquet')
print(f'seed {seed}: 2 Dec {len(T)} launches, P>=0.2 {(T.p >= 0.2).mean():.3f}', flush=True)
