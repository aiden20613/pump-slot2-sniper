"""hotfix NIGHTLY walk-forward = research/f1fix/wf.py (same rows, target, PARAMS, 300 rounds, seed, q98 cut of LAST scores) with
model-level fixes against the factory 'hot copy' bait:
  A   monotone -1 (score can only go DOWN when the input goes up) on every *crash* input
  B1  monotone -1 on copy-count inputs (same name / template / shape / amount copies in the recent window)
  B2  drop the 1-hour 'hot pattern' return inputs (6 h versions kept)
Variant name = <BASE>_<FIX>, BASE in V0 (old F1, 97 inputs) / V1F (live, 146 inputs); FIX in A, B1, B2, AB (=A+B1), ABB (=A+B1+B2),
or plain V0 / V1F (reproduction check of f1fix scores).
    python wf.py VARIANT SEED DAY [DAY..]   env NT threads, MC monotone method (default intermediate), SAVE=1 saves the model
-> cache/scores/<VAR>_s<seed>_<D>.parquet: mint, day, s, cut, cut99
NO LOOK-AHEAD: a day-D model trains on rows of days < D-1 only; D-1 only sets the cutoff.
"""
import json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
F = '/root/aiden-bot/research/f1fix/cache'          # read-only (reused cache: X.npy, meta, cols)
H = '/root/aiden-bot/research/hotfix/cache'
C = json.load(open(f'{F}/cols.json'))
ALL = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
BASES = {'base': C['FP'], 'V0': C['FP'] + C['FAST'], 'V1F': C['FP'] + C['FAST'] + C['NEW'] + C['F2']}
CRASH = ['rw_crash_6h', 'tpl_crash_6h', 'shp_crash_6h', 'csh_crash_6h', 'cp_crash_1h', 'th_crash_1h',
         'k_ix_crash6h', 'k_full_crash6h', 'k_lay_crash6h']
COPYN = ['cp_n_15m', 'cp_n_1h', 'name_others_1h', 'tpl_n_1h', 'shp_n_1h',
         'nm_n10', 'nm_n30', 'nm_n60', 'sy_n10', 'sy_n30', 'sy_n60',          # same name / symbol counts (FAST)
         'dv_n60', 'dv_n6h', 'tb_n6h',                                      # same-amount memory counts (f1fix NEW)
         'nmf_n60', 'syf_n60']                                              # same name / symbol factory launches (F2)
HOT1H = ['k_full_ret1h', 'k_ix_ret1h', 'k_lay_ret1h', 'cp_best_1h', 'cp_ret_1h', 'tpl_ret_1h', 'shp_ret_1h', 'th_ret_1h',
         'th_good_1h', 'rw_max_1h']
FIXES = {'A': (CRASH, False), 'B1': (COPYN, False), 'B2': ([], True), 'AB': (CRASH + COPYN, False), 'ABB': (CRASH + COPYN, True)}
for c in CRASH + COPYN + HOT1H: assert c in ALL, c
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 1)))

def spec(var):
    base, _, fix = var.partition('_')
    fs = list(BASES[base]); mono = None
    if fix:
        neg, drop = FIXES[fix]
        if drop: fs = [c for c in fs if c not in HOT1H]
        mono = [-1 if c in neg else 0 for c in fs]
    return fs, mono

t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

if __name__ == '__main__':
    var, k = sys.argv[1], int(sys.argv[2]); oos = sys.argv[3:]
    fs, mono = spec(var)
    cols = np.array([ALL.index(c) for c in fs])
    Xm = np.load(f'{F}/X.npy', mmap_mode='r')
    Mk = pd.read_parquet(f'{F}/meta.parquet', columns=['mint', 'day', 'ret'])
    y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1)
    mint = Mk.mint.to_numpy(); day = Mk.day.to_numpy(); days = sorted(set(day))
    P = dict(PARAMS)
    if mono is not None and any(mono):
        P.update(monotone_constraints=mono, monotone_constraints_method=os.environ.get('MC', 'intermediate'))
    def mat(ix):
        A = np.asarray(Xm[ix]); return A if len(cols) == Xm.shape[1] else np.ascontiguousarray(A[:, cols])
    for D in oos:
        out = f'{H}/scores/{var}_s{k}_{D}.parquet'
        if os.path.exists(out): continue
        last = days[days.index(D) - 1]
        itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]; ite = np.nonzero(day == D)[0]
        t1 = time.time()
        ds = lgb.Dataset(mat(itr), y[itr], feature_name=fs, free_raw_data=True)
        m = lgb.train({**P, 'seed': k}, ds, num_boost_round=300); del ds
        pc = m.predict(mat(icu)); pt = m.predict(mat(ite))
        cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
        if os.environ.get('SAVE') or D == '2026-12-02': m.save_model(f'{H}/models/{var}_s{k}_{D}.txt')
        pd.DataFrame({'mint': mint[ite], 'day': D, 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'{var} {k} {D}: {len(fs)} inputs, {sum(1 for v in (mono or []) if v)} monotone, train {len(itr)} rows, '
            f'{time.time()-t1:.0f}s, cut {cut:.5f}, picks {(pt >= cut).sum()}')
