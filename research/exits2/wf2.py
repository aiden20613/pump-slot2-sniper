"""Walk-forward F1 retrained on each exit rule's own result. Copy of research/rugwave/wf.py variant F1 (fp 81 + 16 FAST
inputs from rugwave/feats.parquet, FAST still built from the stored +30/-20/120 s ret/secs as in production); ONLY the
target changes: y = clip(ret_RULE, -1, 1), ret_RULE from sim2.py (launches without any recorded trade keep stored ret).
Same rows (no gap / re-created / NaN stored ret), PARAMS, 300 rounds, day D: train days < D-1, cut = q98 on D-1.
    python wf2.py RULE SEED [SEED ...]   -> scratch/exits2/scores/<RULE>_s<seed>_<D>.parquet"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
S = '/root/.hermes/cache/scratch/exits2'; RW = '/root/aiden-bot/research/rugwave'
os.makedirs(f'{S}/scores', exist_ok=True)
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2)
ROUNDS = 300
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
fs = FP + FAST
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)
rule = sys.argv[1]; seeds = [int(x) for x in sys.argv[2:]]
L = pd.concat([pd.read_parquet(f, columns=['mint', 'day', 'gap', 'ret'] + FP)
               for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))], ignore_index=True)
dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
L = L[~dup].reset_index(drop=True); recre = recre[~dup].reset_index(drop=True)
keep = (L.day <= '2026-11-25').to_numpy()   # rugwave/feats.parquet (FAST inputs) ends 25 Nov, as in the baseline run
L = L[keep].reset_index(drop=True); recre = recre[keep].reset_index(drop=True)
X = pd.read_parquet(f'{RW}/feats.parquet', columns=['mint', 'recreated'] + FAST)
X = X[~X.recreated].drop(columns='recreated')
L = L.merge(X, on='mint', how='left', validate='1:1'); assert L[FAST[0]].notna().all()
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint'])
if rule == 'STORED':   # parity check: y = stored ret, must reproduce rugwave/scores/F1_*
    SM = pd.DataFrame({'mid': T.mid, 'ret_STORED': np.nan})
else:
    SM = pd.concat([pd.read_parquet(f, columns=['mid', f'ret_{rule}']) for f in sorted(glob.glob(f'{S}/sim/*.parquet'))])
T = T.merge(SM, on='mid', how='left')
L = L.merge(T[['mint', f'ret_{rule}']], on='mint', how='left', validate='1:1')
log(f'{rule}: sim ret for {L[f"ret_{rule}"].notna().mean()*100:.2f}% of launches (rest = no recorded trade -> stored ret)')
L['y'] = L[f'ret_{rule}'].fillna(L.ret).clip(-1, 1)
ok = (~L.gap.fillna(False) & ~recre & L.ret.notna()).to_numpy()
if rule != 'STORED':   # launches whose relay hour is missing/corrupt (cover.py): rule result unknown -> not trained on
    CV = T[['mint']].assign(covered=pd.read_parquet(f'{S}/cover.parquet').set_index('mid').covered.reindex(T.mid).to_numpy())
    cov = L[['mint']].merge(CV, on='mint', how='left').covered.fillna(False).to_numpy(bool)
    log(f'{rule}: dropping {(ok & ~cov).sum()} trainable launches in uncovered relay hours'); ok &= cov
L = L[ok].reset_index(drop=True)
days = sorted(L.day.unique()); oos = [d for d in days if d >= os.environ.get('FIRST_OOS', '2026-10-30') and d <= os.environ.get('LAST_OOS', '2026-11-26')]
log(f'{rule}: {len(fs)} inputs, {len(L)} rows, {len(oos)} OOS days {oos[0]}..{oos[-1]}, mean y {L.y.mean():+.4f}')
for seed in seeds:
    for D in oos:
        out = f'{S}/scores/{rule}_s{seed}_{D}.parquet'
        if os.path.exists(out): continue
        last = days[days.index(D) - 1]
        tr = L[L.day < last]; cu = L[L.day == last]; te = L[L.day == D]
        m = lgb.train({**PARAMS, 'seed': seed}, lgb.Dataset(tr[fs], tr.y), num_boost_round=ROUNDS)
        pc = m.predict(cu[fs]); cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
        st = m.predict(te[fs])
        pd.DataFrame({'mint': te.mint.values, 'day': D, 's': st, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'{rule} seed {seed} {D}: train {len(tr)} rows (..{tr.day.max()}), cut {cut:.5f}, picks {(st >= cut).sum()}')
        del m
log('done')
