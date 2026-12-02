"""Walk-forward F1 + relay traces, exactly like research/rugwave/wf.py (daily retrain on days < LAST, cutoff = q98 of LAST,
trade day D, 300 rounds, daily.py PARAMS, num_threads from NT env (<= 2)).
    python wf.py VARIANT SEED [SEED ...]        env DAYS=d1,d2 (only these trading days), NT=1|2
Variants: F1 (= live; parity vs rugwave scores), A (F1 + all traces), A-<group> (A without one trace group), F1+<group>.
Writes S/scores/<variant>_s<seed>_<D>.parquet (mint, day, s, cut, cut99) and S/imp/...
"""
import glob, json, os, sys, time
import numpy as np, pandas as pd
import lightgbm as lgb
S = '/root/.hermes/cache/scratch/protect/fac'
os.makedirs(f'{S}/scores', exist_ok=True); os.makedirs(f'{S}/imp', exist_ok=True)
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=int(os.environ.get('NT', 2)))
ROUNDS = 300
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
assert len(FP) == 81
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
GROUPS = {
    'packed': ['c_multi_te_share', 'c_max_te_tx', 'c_n_wallets_shared_tx', 'c_buys_per_wallet01', 'c_n_buy_tx01', 'pk_rugsh6h'],
    'tipfee': ['c_fee_sol', 'x_n_xfers', 'c_no_xfer_create', 'x_jito_tip', 'x_cu_price', 'x_cu_limit', 'nt_rugsh6h'],
    'wallet': ['c_w_prev_rugshare', 'c_w_with_rug', 'c_w_known_share', 'c_w_prev_rugs', 'c_w_prev_launches'],
    'amtcu': ['c_b01_round', 'x_cu', 'c_ata_first_share', 'c_cb_first_share', 'c_b01_top_share', 'c_b01_med', 'c_b01_n_ge1',
              'c_creator_left_sol', 'c_creator_pre_sol', 'x_n_keys', 'x_alt'],
}
TRALL = sum(GROUPS.values(), [])
VAR = {'F1': FP + FAST, 'A': FP + FAST + TRALL}
for gname, gl in GROUPS.items():
    VAR[f'A-{gname}'] = FP + FAST + [c for c in TRALL if c not in gl]
    VAR[f'F1+{gname}'] = FP + FAST + gl
FIRST_OOS = '2026-10-30'
t0 = time.time()
def log(m): print(f'[{time.strftime("%H:%M:%S")} {time.time()-t0:6.0f}s] {m}', flush=True)

def load(var):
    L = pd.concat([pd.read_parquet(f, columns=['mint', 'day', 'gap', 'ret'] + FP)
                   for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))], ignore_index=True)
    dup = L.mint.duplicated(keep='first'); recre = L.mint.duplicated(keep=False) & ~dup
    L = L[~dup].reset_index(drop=True); recre = recre[~dup].reset_index(drop=True)
    X = pd.read_parquet(f'{S}/feats.parquet', columns=['mint', 'recreated'] + FAST)
    X = X[~X.recreated].drop(columns='recreated')
    L = L.merge(X, on='mint', how='left', validate='1:1')
    assert L[FAST[0]].notna().all()
    tr = [c for c in VAR[var] if c in TRALL]
    if tr:
        L = L.merge(pd.read_parquet(f'{S}/traces.parquet', columns=['mint'] + tr), on='mint', how='left', validate='1:1')
    L['y'] = L.ret.clip(-1, 1)
    ok = (~L.gap.fillna(False) & ~recre & L.ret.notna()).to_numpy()
    return L[ok].reset_index(drop=True)

def load_np(var):
    """same rows/order/values as load(var), as one float64 matrix (memory: no DataFrame copies per day)."""
    fs = VAR[var]; tr = [c for c in fs if c in TRALL]
    X = pd.read_parquet(f'{S}/feats.parquet', columns=['mint', 'recreated'] + FAST); X = X[~X.recreated].drop(columns='recreated').set_index('mint')
    Tt = pd.read_parquet(f'{S}/traces.parquet', columns=['mint'] + tr).set_index('mint') if tr else None
    seen = set(); parts = []; meta = []
    for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')):
        d = pd.read_parquet(f, columns=['mint', 'day', 'gap', 'ret'] + FP)
        meta.append(d[['mint', 'day', 'gap', 'ret']]); parts.append(d)
    M = pd.concat(meta, ignore_index=True)
    dup = M.mint.duplicated(keep='first'); recre = (M.mint.duplicated(keep=False) & ~dup).to_numpy()
    ok_all = (~dup).to_numpy() & ~recre & ~M.gap.fillna(False).astype(bool).to_numpy() & M.ret.notna().to_numpy()
    rows = []; off = 0
    for d in parts:
        n = len(d); okp = ok_all[off:off + n]; off += n
        d = d[okp]
        A = d[FP].join(X, on='mint') if False else pd.concat([d[FP].reset_index(drop=True), X.reindex(d.mint).reset_index(drop=True)], axis=1)
        assert A[FAST[0]].notna().all()
        if tr: A = pd.concat([A, Tt.reindex(d.mint).reset_index(drop=True)], axis=1)
        rows.append(A[fs].to_numpy(np.float64))
    del parts
    Xm = np.vstack(rows); del rows
    Mk = M[ok_all].reset_index(drop=True)
    return Xm, Mk.mint.to_numpy(), Mk.day.to_numpy(), Mk.ret.clip(-1, 1).to_numpy(np.float64)

if __name__ == '__main__':
    var = sys.argv[1]; seeds = [int(x) for x in sys.argv[2:]]
    fs = VAR[var]; Xm, mint, day, y = load_np(var)
    days = sorted(set(day)); oos = [d for d in days if d >= FIRST_OOS]
    if os.environ.get('DAYS'): oos = [d for d in oos if d in os.environ['DAYS'].split(',')]
    log(f'{var}: {len(fs)} inputs, {len(y)} rows, {len(oos)} OOS days {oos[0]}..{oos[-1]}')
    for seed in seeds:
        for D in oos:
            out = f'{S}/scores/{var}_s{seed}_{D}.parquet'
            if os.path.exists(out): continue
            last = days[days.index(D) - 1]
            itr = day < last; icu = day == last; ite = day == D
            ds = lgb.Dataset(Xm[itr], y[itr], feature_name=fs)
            m = lgb.train({**PARAMS, 'seed': seed}, ds, num_boost_round=ROUNDS); del ds
            pc = m.predict(Xm[icu]); cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
            st = m.predict(Xm[ite])
            pd.DataFrame({'mint': mint[ite], 'day': D, 's': st, 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
            g = pd.Series(m.feature_importance('gain'), index=fs)
            pd.DataFrame({'var': var, 'seed': seed, 'day': D, 'feat': fs, 'gain': (g / g.sum()).values}).to_parquet(f'{S}/imp/{var}_s{seed}_{D}.parquet')
            os.replace(out + '.tmp', out)
            log(f'{var} seed {seed} {D}: train {int(itr.sum())} rows (..{last}), cut {cut:.5f}, picks {(st >= cut).sum()}')
            del m
    log('done')
