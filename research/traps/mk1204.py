"""4 Dec (partial day): V1F live scores from the replay of the live binary + live model (model day 12-03, = seed 1 production)
-> cache/scores/V1F_s1_2026-12-04.parquet ; and the 146 + 7 input rows of 4 Dec -> cache/X1204.npy, cache/M1204.parquet
(146 mapped by name as research/live/explain_v1f.py; checks the python score of models-live/f1fix.txt == replay score)."""
import json, re, numpy as np, pandas as pd, lightgbm as lgb
B = '/root/aiden-bot'; C = f'{B}/research/traps/cache'
def arr(path, name):
    s = open(path).read(); m = re.search(rf'pub const {name}: \[&str; \w+\] = \[(.*?)\];', s, re.S)
    return re.findall(r'"([^"]+)"', m.group(1))
ALL = arr(f'{B}/src/engine.rs', 'FEATURES') + arr(f'{B}/src/live/f1.rs', 'FAST') + arr(f'{B}/src/live/facmodel.rs', 'NEWI') + arr(f'{B}/src/live/facmodel.rs', 'FI')
fs = json.load(open(f'{C}/cols_l.json')); TW = json.load(open(f'{C}/cols_tw.json'))
idx = [ALL.index(n) for n in fs]
rows, X = [], []
for l in open(f'{C}/replay_1204.jsonl'):
    d = json.loads(l); f = d.get('f1fix')
    if not f or f.get('s') is None: continue
    v = np.array([np.nan if x is None else x for x in d['feats'] + d['fast'] + f['new'] + f['fac']], float)
    X.append(v[idx]); rows.append((d['mint'], d['t0'], f['s'], f['cut'], f['cut_q99']))
M = pd.DataFrame(rows, columns=['mint', 'ts', 's', 'cut', 'cut99']); X = np.array(X)
keep = ~M.mint.duplicated().to_numpy(); M = M[keep].reset_index(drop=True); X = X[keep]
bst = lgb.Booster(model_file=f'{B}/models-live/f1fix.txt'); assert bst.feature_name() == fs
p = bst.predict(X); print('rows', len(M), 'max |py - replay|', np.abs(p - M.s.to_numpy()).max())
M['day'] = '2026-12-04'
M[['mint', 'day', 's', 'cut', 'cut99']].to_parquet(f'{C}/scores/V1F_s1_2026-12-04.parquet')
W = pd.read_parquet(f'{C}/wfeat.parquet').set_index('mint').reindex(M.mint)
for c in ('tw_known', 'tw_ntrap', 'tw_fixed'): W[c] = W[c].fillna(0)
np.save(f'{C}/X1204.npy', np.hstack([X, W[TW].to_numpy(float)])); M[['mint', 'day', 'ts']].to_parquet(f'{C}/M1204.parquet')
O = pd.read_parquet(f'{C}/out_1204.parquet'); print('with outcome', M.mint.isin(O.mint).mean(), 'picks', (M.s >= M.cut).sum())
