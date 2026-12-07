"""FACTORY SPECIALIST walk-forward (nightly like facgate/wf.py: trading day D, LAST = D-1, train days < LAST).
Rows = launches flagged by gate GATE only (point-in-time gate: M3 = DP20|MB50|TRAPT, or DP20).
Target = clip(ret, -1, 1) under the live exit (+30/-20/120 s at slot 2) = same target as V1F.
Inputs: FS = V1F 146 + wave inputs (cache/spec_feat.parquet); F146 = V1F 146 only (control: do the wave inputs help?).
LightGBM regression, small-data params (num_leaves 15, min_data_in_leaf 50, 300 rounds, lr 0.03).
Stores scores of gated rows of D (which=D) and LAST (which=L) -> cache/spec/<GATE>_<FSET>_s<seed>.parquet,
plus gain importance of the 4 Dec model (seed) and training rows per day.
usage: spec.py GATE FSET SEED [SEED...]   env NT threads"""
import json, os, sys, time, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import load_g, gate
T = '/root/aiden-bot/research/traps/cache'; O = '/root/aiden-bot/research/facspec/cache'
GATE, FSET = sys.argv[1], sys.argv[2]; SEEDS = [int(s) for s in sys.argv[3:]]
os.makedirs(f'{O}/spec', exist_ok=True)
t00 = time.time()
def log(m): print(f'[{time.time()-t00:5.0f}s] {m}', flush=True)
fs = json.load(open(f'{T}/cols_l.json'))
G = load_g(); gm = gate(G, GATE.replace('+', '|'))
SF = pd.read_parquet(f'{O}/spec_feat.parquet').set_index('mint')
mints = G.index[gm.to_numpy()]
assert mints.isin(SF.index).all()
# V1F inputs of gated rows (cache the matrix)
cx = f'{O}/specX_{GATE}.npz'
if not os.path.exists(cx):
    Mk = pd.read_parquet(f'{T}/ML.parquet', columns=['mint']); pos = pd.Series(np.arange(len(Mk)), index=Mk.mint)
    M4 = pd.read_parquet(f'{T}/M1204.parquet'); pos4 = pd.Series(np.arange(len(M4)), index=M4.mint)
    Xm = np.load(f'{T}/XL.npy', mmap_mode='r'); X4 = np.load(f'{T}/X1204.npy', mmap_mode='r')
    A = np.full((len(mints), len(fs)), np.nan)
    i1 = pos.reindex(mints).to_numpy(); ok = np.isfinite(i1)
    A[ok] = np.asarray(Xm[np.sort(i1[ok].astype(np.int64))])[np.argsort(np.argsort(i1[ok]))]
    i4 = pos4.reindex(mints).to_numpy(); ok4 = np.isfinite(i4) & ~ok
    A[ok4] = np.asarray(X4[i4[ok4].astype(np.int64)])[:, :len(fs)]
    assert (ok | ok4).all(), (ok | ok4).mean()
    np.savez(cx, A=A, mints=np.asarray(mints))
Z = np.load(cx, allow_pickle=True); A = Z['A']; assert (Z['mints'] == np.asarray(mints)).all()
wcols = [c for c in SF.columns if c not in ('g_m3', 'g_dp20')]
if FSET == 'FS': X = np.hstack([A, SF.loc[mints, wcols].to_numpy(float)]); names = fs + wcols
else: X = A; names = fs
day = G.loc[mints, 'day'].to_numpy(); ret = G.loc[mints, 'ret'].to_numpy(float)
y = np.clip(ret, -1, 1); has = np.isfinite(y)
days = sorted(set(G.day)); DAYS = pd.date_range('2026-10-30', '2026-12-04').strftime('%Y-%m-%d').tolist()
P = dict(objective='regression', learning_rate=0.03, num_leaves=15, min_data_in_leaf=50, feature_fraction=0.8, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
log(f'{GATE} {FSET}: gated rows {len(mints)}, inputs {X.shape[1]}')
for s in SEEDS:
    out, info = [], []
    for D in DAYS:
        last = days[days.index(D) - 1]
        tr = np.nonzero((day < last) & has)[0]
        if len(tr) < 500:            # too few gated training rows (DP gate starts 30 Oct) -> no specialist that day
            info.append(dict(tday=D, train_rows=len(tr), train_tp=np.nan, train_rug=np.nan, gated_D=int((day == D).sum()))); continue
        m = lgb.train({**P, 'seed': s}, lgb.Dataset(X[tr], y[tr], feature_name=names), num_boost_round=300)
        for w, dd in (('D', D), ('L', last)):
            i = np.nonzero(day == dd)[0]
            out.append(pd.DataFrame({'mint': mints[i], 'sday': dd, 'tday': D, 'which': w, 's': m.predict(X[i])}))
        info.append(dict(tday=D, train_rows=len(tr), train_tp=float((ret[tr] >= 0.28).mean()), train_rug=float((ret[tr] < -0.4).mean()),
                         gated_D=int((day == D).sum())))
        if D == '2026-12-04':
            imp = pd.DataFrame({'input': names, 'gain': m.feature_importance('gain')}).sort_values('gain', ascending=False)
            imp['share'] = imp.gain / imp.gain.sum(); imp.to_csv(f'{O}/spec/imp_{GATE}_{FSET}_s{s}.csv', index=False)
    pd.concat(out, ignore_index=True).to_parquet(f'{O}/spec/{GATE}_{FSET}_s{s}.parquet', index=False)
    pd.DataFrame(info).to_csv(f'{O}/spec/info_{GATE}_{FSET}_s{s}.csv', index=False)
    log(f'seed {s} done')
