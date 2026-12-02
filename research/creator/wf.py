"""Walk-forward like research/rugmem/wf.py (same rows, params, rounds, cutoff), variants with creator-wallet inputs.

    python wf.py VARIANT SEED [SEED ...]
G = fp (81) + creator inputs (13); H = fp + 16 fast rug-memory inputs (F1) + creator inputs.
Writes scores/<variant>_s<seed>_<D>.parquet (mint, day, s, cut). base / F1 scores are reused from research/rugmem/scores.
"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/research/creator')
from build import NEW

R = '/root/aiden-bot/research/creator'; RM = '/root/aiden-bot/research/rugmem'
os.makedirs(f'{R}/scores', exist_ok=True)
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2)
ROUNDS = 300
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
VAR = {'G': FP + NEW, 'H': FP + FAST + NEW}
FIRST_OOS = '2026-10-30'

t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

var = sys.argv[1]; seeds = [int(x) for x in sys.argv[2:]]
fs = VAR[var]
L = pd.concat([pd.read_parquet(f, columns=['mint', 'day', 'gap', 'ret'] + FP)
               for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))], ignore_index=True)
dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
L = L[~dup].reset_index(drop=True); recre = recre[~dup].reset_index(drop=True)
if var == 'H':
    X = pd.read_parquet(f'{RM}/feats.parquet', columns=['mint', 'recreated'] + FAST)
    X = X[~X.recreated].drop(columns='recreated')
    L = L.merge(X, on='mint', how='left', validate='1:1')
    assert L[FAST[0]].notna().all()
C = pd.read_parquet(f'{R}/feats.parquet', columns=['mint'] + NEW)
L = L.merge(C, on='mint', how='left', validate='1:1')
log(f'creator inputs present on {L.cw_user_pre.notna().mean()*100:.2f}% of rows')
L['y'] = L.ret.clip(-1, 1)
ok = (~L.gap.fillna(False) & ~recre & L.ret.notna()).to_numpy()
L = L[ok].reset_index(drop=True)
days = sorted(L.day.unique()); oos = [d for d in days if d >= FIRST_OOS]
log(f'{var}: {len(fs)} inputs, {len(L)} rows, {len(oos)} OOS days {oos[0]}..{oos[-1]}')
for seed in seeds:
    for D in oos:
        out = f'{R}/scores/{var}_s{seed}_{D}.parquet'
        if os.path.exists(out): continue
        last = days[days.index(D) - 1]
        tr = L[L.day < last]; cu = L[L.day == last]; te = L[L.day == D]
        m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(tr[fs], tr.y), num_boost_round=ROUNDS)
        cut = float(np.quantile(m.predict(cu[fs]), 0.98))
        st = m.predict(te[fs])
        pd.DataFrame({'mint': te.mint.values, 'day': D, 's': st, 'cut': cut}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'{var} seed {seed} {D}: train {len(tr)} rows (..{tr.day.max()}), cut {cut:.5f}, picks {(st >= cut).sum()}')
        if seed == 1:
            imp = pd.Series(m.feature_importance('gain'), index=fs)
            imp.rename(D).to_frame().T.to_parquet(f'{R}/imp_{var}_{D}.parquet')
        del m
log('done')
