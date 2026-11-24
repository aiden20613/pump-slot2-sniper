"""F1 parity for aiden-live on one recorded day (default 2026-11-23).

    python check_f1.py REPLAY.jsonl DAY MODEL_DIR FAST_PARQUET

REPLAY.jsonl: `aiden-live f1-replay` output (engine decisions + live fast inputs + Rust F1 score, model MODEL_DIR).
FAST_PARQUET: learner/f1_daily.py --fast-out (the 16 inputs of every launch, build.py's code).
 0) learner/f1_daily.py's fast inputs vs research/rugmem/feats.parquet (build.py) on every launch of every day
 1) replay decisions vs the launch table (missing / extra launches); fp's 81 inputs replay vs table
 2) the 16 fast inputs: live replay vs build.py per input (exact-match rate; counts exact, |diff| < 1e-9 otherwise)
 3) scores: Rust (replay) vs Python lightgbm on the replay's own vectors (predictor parity) and on the table rows
    (end to end); cutoff; picks overlap live vs Python
 4) Python F1 picks of DAY vs research/rugmem/scores/F1_s*_DAY picks (wf.py, 2 threads, seeds 1-4)
"""
import json, sys
import numpy as np, pandas as pd
import lightgbm as lgb

rp, day, mdir, fastp = sys.argv[1:5]
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
meta = json.load(open(f'{mdir}/f1.json'))
fs = meta['features']; FP = fs[:81]
ENG = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert FP == ENG

def eq(a, b, tol=0.0):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol)

# 0) learner vs build.py
P = pd.read_parquet(fastp)
B = pd.read_parquet('/root/aiden-bot/research/rugmem/feats.parquet', columns=['mint', 'ts'] + FAST)
B = B[B.ts <= P.ts.max()].iloc[:len(P)]
print(f'0) learner/f1_daily.py fast inputs vs research build.py feats.parquet: {len(P)} rows (all days), same mints/order {(P.mint.values == B.mint.values[:len(P)]).all()}')
print('   exact-equal share per input: ' + ', '.join(f'{c} {eq(P[c], B[c]).mean()*100:.4f}%' for c in FAST))

# 1) replay vs table
R = pd.DataFrame([json.loads(l) for l in open(rp)])
d0 = pd.Timestamp(day, tz='UTC').timestamp(); d1 = d0 + 86400
R = R[(R.t0 >= d0) & (R.t0 < d1)]
L = pd.read_parquet(f'/root/aiden-bot/pipeline/launches/{day}.parquet')
L['recreated'] = L.mint.duplicated(keep='first')
L = L.merge(P[P.mint.isin(L.mint)].drop_duplicates('mint')[['mint'] + FAST], on='mint', how='left')
print(f'\n1) {day}: table {len(L)} rows ({L.recreated.sum()} re-created copies, {L.gap.sum()} gap), replay decisions {len(R)} '
      f'({R.mint.duplicated().sum()} repeated mints)')
Rf = R.drop_duplicates('mint', keep='first')
Lf = L[~L.recreated]
print(f'   table launches missing from the replay {(~Lf.mint.isin(Rf.mint)).sum()}, replay launches not in the table {(~Rf.mint.isin(Lf.mint)).sum()}')
M = Lf.merge(Rf, on='mint', how='inner', suffixes=('', '_r'))
FR = np.array([[np.nan if v is None else v for v in x] for x in M.feats], float)
fe = np.array([eq(FR[:, j], M[f].to_numpy(float)) for j, f in enumerate(ENG)])
print(f'   fp 81 inputs replay vs table on {len(M)} launches: all 81 equal on {fe.all(axis=0).mean()*100:.3f}% of launches; '
      f'worst input {ENG[int(fe.mean(axis=1).argmin())]} {fe.mean(axis=1).min()*100:.3f}%')

# 2) fast inputs
FA = np.array([[np.nan if v is None else v for v in x] for x in M.fast], float)
print(f'\n2) fast inputs, live replay vs build.py, {len(M)} launches of {day}:')
allok = np.ones(len(M), bool)
for j, c in enumerate(FAST):
    ok = eq(FA[:, j], M[c].to_numpy(float), 0 if c.split('_', 1)[1] in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60') else 1e-9)
    allok &= ok
    print(f'   {c:14} {ok.mean()*100:8.4f}%  ({(~ok).sum()} differ)')
print(f'   all 16 equal on {allok.mean()*100:.4f}% of launches ({(~allok).sum()} launches differ)')
bad = M[~allok]
if len(bad):
    cols = ['mint', 'name', 'symbol', 'ts', 'gap']
    show = bad[cols].copy()
    for j, c in enumerate(FAST):
        diff = ~eq(FA[~allok, j], bad[c].to_numpy(float), 1e-9)
        show[c] = [f'{a}->{b}' if dd else '' for a, b, dd in zip(bad[c], FA[~allok, j], diff)]
    show = show.loc[:, (show != '').any()]
    print('   differing launches (build.py -> live):'); print(show.head(40).to_string(index=False))

# 3) scores
bst = lgb.Booster(model_file=f'{mdir}/f1.txt')
Xr = np.hstack([FR[:, [ENG.index(f) for f in FP]], FA])
s_py_r = bst.predict(Xr)
s_rs = M.score.to_numpy(float)
dpr = np.abs(s_py_r - s_rs)
print(f'\n3) scores on {len(M)} launches; cutoff (f1.json, q98 of {meta["model_day"]}) {meta["cutoff"]:.6f}')
print(f'   predictor: Rust vs Python lightgbm on the same vectors: max |diff| {dpr.max():.3e}, exact {(dpr == 0).mean()*100:.2f}%')
s_py = bst.predict(M[fs])
dd = np.abs(s_py - s_rs)
print(f'   end to end: live replay vs Python on the table + build.py inputs: max |diff| {dd.max():.3e}, |diff| < 1e-9 on {(dd < 1e-9).mean()*100:.3f}%')
ok = (~M.gap.fillna(False) & M.ret.notna()).to_numpy()
cut = meta['cutoff']
pk_live = set(M.mint[(s_rs >= cut)]); pk_py = set(M.mint[(s_py >= cut)])
pk_py_ok = set(M.mint[(s_py >= cut) & ok])
print(f'   picks (score >= cutoff): live {len(pk_live)}, Python {len(pk_py)}, both {len(pk_live & pk_py)}; '
      f'Python picks on non-gap rows {len(pk_py_ok)}')
nd = ~(np.abs(s_py - s_rs) < 1e-9)
if nd.any():
    flip = ((s_py >= cut) != (s_rs >= cut))
    print(f'   launches with a different score {nd.sum()}, of them crossing the cutoff {flip.sum()}')

# 4) vs research wf.py picks
L2 = L[~L.recreated & ~L.gap.fillna(False) & L.ret.notna()]
s_d = bst.predict(L2[fs])
mine = set(L2.mint[s_d >= cut])
print(f'\n4) Python F1 (seed 1, 4 threads) picks on {day}: {len(mine)}; mean ret {L2.ret[s_d >= cut].clip(-1, 1).mean()*100:+.2f}%/buy')
for sd in (1, 2, 3, 4):
    try:
        S = pd.read_parquet(f'/root/aiden-bot/research/rugmem/scores/F1_s{sd}_{day}.parquet')
    except FileNotFoundError:
        continue
    rp_ = set(S.mint[S.s >= S.cut])
    x = S.merge(pd.DataFrame({'mint': L2.mint.values, 'mine': s_d}), on='mint')
    print(f'   wf.py seed {sd}: cut {S.cut.iloc[0]:.6f} (mine {cut:.6f}), picks {len(rp_)}, overlap with mine {len(rp_ & mine)} '
          f'({len(rp_ & mine)/max(len(mine),1)*100:.0f}%); score corr {np.corrcoef(x.s, x.mine)[0,1]:.4f}, max |diff| {np.abs(x.s - x.mine).max():.2e}')
