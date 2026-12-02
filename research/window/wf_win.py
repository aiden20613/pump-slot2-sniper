"""Window / recency-weight variants of the F1 walk-forward (copy of research/rugwave/wf.py; only the training rows/weights change).
    python wf_win.py TAG SEED...   TAG = w7 / w14 / w21 (train on the last N days before LAST) or h7 / h14 (half-life weights)
"""
"""Walk-forward fp training exactly like learner/daily.py, per variant x seed (checkpointed per LAST day).

For trading day D: LAST = D - 1; model trained on days < LAST (no gap / re-created / NaN ret), y = clip(ret, -1, 1),
daily.py PARAMS (num_threads 2 here; only speed), 300 rounds; scores LAST (cutoff = 98th pct) and D (trading).
Writes scores/<variant>_s<seed>_<D>.parquet: mint, day, s, cut (cut = LAST's q98).

    python wf.py VARIANT SEED [SEED ...]
Variants: base (fp's 81 inputs), F1 (fp + 16 fast rug-memory inputs), F2 (F1 with cp_* copy inputs on the folded key).
"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb

R = '/root/aiden-bot/research/rugwave'
os.makedirs(f'{R}/scores', exist_ok=True); os.makedirs(f'{R}/imp', exist_ok=True)
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2)
ROUNDS = 300
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
CPF = {f'cp_{c}': f'cpf_{c}' for c in ('n_15m', 'n_1h', 'first_age_m', 'best_1h', 'ret_1h', 'crash_1h')}
MK = ['mk_rug15', 'mk_rug30', 'mk_rug60', 'mk_n15', 'mk_n30', 'mk_n60', 'mk_rate10', 'mk_ret60']
VAR = {'base': FP, 'F1': FP + FAST, 'F1M': FP + FAST + MK}
FIRST_OOS = '2026-10-30'

t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

var = 'F1'; tag = sys.argv[1]; seeds = [int(x) for x in sys.argv[2:]]   # tag: wN = last N days only, hH = half-life H days weights
fs = VAR[var]
R_OUT = '/root/aiden-bot/research/window'; os.makedirs(f'{R_OUT}/scores', exist_ok=True)
L = pd.concat([pd.read_parquet(f, columns=['mint', 'day', 'gap', 'ret'] + FP)
               for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))], ignore_index=True)
L = L[L.day <= '2026-11-25'].reset_index(drop=True)   # feats.parquet (fast inputs) ends 25 Nov, like the baseline scores
dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
L = L[~dup].reset_index(drop=True); recre = recre[~dup].reset_index(drop=True)
if var != 'base':
    X = pd.read_parquet(f'{R}/feats.parquet', columns=['mint', 'recreated'] + FAST + list(CPF.values()))
    X = X[~X.recreated].drop(columns='recreated')
    L = L.merge(X, on='mint', how='left', validate='1:1')
    L = L.merge(pd.read_parquet(f'{R}/mkt.parquet', columns=['mint'] + MK), on='mint', how='left', validate='1:1')
    assert L[FAST[0]].notna().all()
L['y'] = L.ret.clip(-1, 1)
ok = (~L.gap.fillna(False) & ~recre & L.ret.notna()).to_numpy()
L = L[ok].reset_index(drop=True)
days = sorted(L.day.unique()); oos = [d for d in days if d >= FIRST_OOS]
log(f'{var}: {len(fs)} inputs, {len(L)} rows, {len(oos)} OOS days {oos[0]}..{oos[-1]}')
for seed in seeds:
    for D in oos:
        out = f'{R_OUT}/scores/{tag}_s{seed}_{D}.parquet'
        if os.path.exists(out): continue
        last = days[days.index(D) - 1]
        tr = L[L.day < last]; cu = L[L.day == last]; te = L[L.day == D]
        age = (pd.Timestamp(last) - pd.to_datetime(tr.day)).dt.days.to_numpy()   # 1 = the day before LAST
        w = None
        if tag.startswith('w'): tr = tr[age <= int(tag[1:])]
        elif tag.startswith('h'): w = 0.5 ** ((age - 1) / float(tag[1:]))
        m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(tr[fs], tr.y, weight=w), num_boost_round=ROUNDS)
        pc = m.predict(cu[fs]); cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
        pd.DataFrame({'mint': te.mint.values, 'day': D, 's': m.predict(te[fs]), 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'{tag} seed {seed} {D}: train {len(tr)} rows (..{tr.day.max()}), cut {cut:.5f}, picks {(m.predict(te[fs]) >= cut).sum()}')
        if False:
            imp = pd.Series(m.feature_importance('gain'), index=fs).sort_values(ascending=False)
            imp.to_csv(f'{R}/importance_F1.csv'); log('top gain: ' + ', '.join(f'{k} {v/imp.sum()*100:.1f}%' for k, v in imp.head(15).items()))
        del m
log('done')
