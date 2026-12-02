"""Walk-forward daily retrain for the paper bot's models, exactly like research/rugmem/wf.py (= learner/daily.py rule).

For trading day D: LAST = D-1; train on days < LAST (no gap / re-created / NaN ret), y = clip(ret,-1,1), daily.py PARAMS,
300 rounds; cutoff = q98 of LAST's scores (ens: q99 over all LAST launches, non-busy = -1e9); score D.
Models: base(27) template(36) shape(49) copy(60) fp(81) = prefixes of fp's features; ens = copy 60 inputs trained on busy
rows (s_buy_sol+dev_sol >= 0.5), mean of 5 boosters with seeds 5*(seed-1)+1..5*seed (repeat 'seed' uses a disjoint set).
fp: re-uses rugmem/scores/base_s<seed>_<D> (the same rule, fp's 81 inputs) where it exists.
    python wf_models.py SEED [SEED ...]   (env MODELS=base,template,... ; THREADS=2)
Writes scratch/modelsveto/scores/<model>_s<seed>_<D>.parquet: mint, day, s, cut, q99cut.
"""
import glob, json, os, sys, time, shutil
import numpy as np, pandas as pd
import lightgbm as lgb

O = '/root/.hermes/cache/scratch/modelsveto/scores'; os.makedirs(O, exist_ok=True)
RM = '/root/aiden-bot/research/rugmem/scores'
TH = int(os.environ.get('THREADS', '2'))
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=TH)
ROUNDS = 300
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
MOD = {'base': FP[:27], 'template': FP[:36], 'shape': FP[:49], 'copy': FP[:60], 'fp': FP, 'ens': FP[:60]}
MODELS = os.environ.get('MODELS', 'base,template,shape,copy,fp,ens').split(',')
FIRST_OOS, LAST_OOS = '2026-10-30', '2026-11-26'
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

L = pd.concat([pd.read_parquet(f, columns=['mint', 'day', 'gap', 'ret'] + FP)
               for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) if f[-18:-8] <= LAST_OOS],
              ignore_index=True)
dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
L = L[~dup].reset_index(drop=True); recre = recre[~dup].reset_index(drop=True)
L['y'] = L.ret.clip(-1, 1)
L = L[(~L.gap.fillna(False) & ~recre & L.ret.notna()).to_numpy()].reset_index(drop=True)
L['busy'] = (L.s_buy_sol + L.dev_sol) >= 0.5
days = sorted(L.day.unique()); oos = [d for d in days if FIRST_OOS <= d <= LAST_OOS]
log(f'{len(L)} rows, OOS {oos[0]}..{oos[-1]} ({len(oos)})')

def fit(tr, fs, seed):
    return lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(tr[fs], tr.y), num_boost_round=ROUNDS)

for seed in [int(x) for x in sys.argv[1:]]:
    for var in MODELS:
        fs = MOD[var]
        for D in oos:
            out = f'{O}/{var}_s{seed}_{D}.parquet'
            if os.path.exists(out): continue
            last = days[days.index(D) - 1]
            tr = L[L.day < last]; cu = L[L.day == last]; te = L[L.day == D]
            if var == 'fp' and os.path.exists(f'{RM}/base_s{seed}_{D}.parquet'):
                Q = pd.read_parquet(f'{RM}/base_s{seed}_{D}.parquet'); Q['q99cut'] = np.nan
                Q.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out); continue
            if var == 'ens':
                sds = list(range(5 * (seed - 1) + 1, 5 * seed + 1))
                trb = tr[tr.busy]
                ms = [fit(trb, fs, sd) for sd in sds]
                def pr(X): return np.where(X.busy.to_numpy(), np.mean([m.predict(X[fs]) for m in ms], axis=0), -1e9)
                sc = pr(cu); cut = float(np.quantile(sc, 0.99)); q99 = cut; st = pr(te)
            else:
                m = fit(tr, fs, seed)
                sc = m.predict(cu[fs]); cut = float(np.quantile(sc, 0.98)); q99 = float(np.quantile(sc, 0.99))
                st = m.predict(te[fs])
            pd.DataFrame({'mint': te.mint.values, 'day': D, 's': st, 'cut': cut, 'q99cut': q99}).to_parquet(out + '.tmp')
            os.replace(out + '.tmp', out)
            log(f'{var} s{seed} {D}: train {len(tr)} (..{tr.day.max()}), cut {cut:.5f}, picks {(st >= cut).sum()}')
log('done')
