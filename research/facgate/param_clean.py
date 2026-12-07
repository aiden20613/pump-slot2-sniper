"""Do the crash / rug-history inputs still push scores UP when V1F is trained on clean (gate-passed) coins only?
Trains trading-day 2026-12-04 models (train days < 2026-12-03, seed 1, wf.py PARAMS) for ALL and C_<gate>, then compares the
average effect (LightGBM pred_contrib) of the key inputs on (a) 4 Dec factory-wave coins and (b) all 4 Dec launches, and the
scores of the Quantum Inu x3 + Pois coins."""
import json, sys, numpy as np, pandas as pd, lightgbm as lgb
T = '/root/aiden-bot/research/traps/cache'; C = '/root/aiden-bot/research/facgate/cache'
fs = json.load(open(f'{T}/cols_l.json'))
P = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8, bagging_fraction=0.8,
         bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2, seed=1)
Xm = np.load(f'{T}/XL.npy', mmap_mode='r'); Mk = pd.read_parquet(f'{T}/ML.parquet', columns=['mint', 'day', 'ret'])
X4 = np.load(f'{T}/X1204.npy')[:, :len(fs)]; M4 = pd.read_parquet(f'{T}/M1204.parquet')
tr = (Mk.day < '2026-12-03').to_numpy(); y = np.clip(Mk.ret.to_numpy(np.float64), -1, 1)
KEY = ['rw_crash_6h', 'dv_rug6h', 'fw_frugshare', 'fw_orugshare', 'k_ix_crash6h', 'k_full_crash6h', 'k_lay_crash6h', 'tpl_crash_6h', 'mb_sol_share', 'pr_fac', 'pr_fac_max']
COINS = {'QInu1': '2ZRTyzCdD8tHMcvi9YAjRQQ3yVyWdz48aiSWGWRmpump', 'QInu2': '9RqP9CPYaJW6bT4uMRxjn4vtUDvuWA89fEAw92QNpump',
         'QInu3': 'Fk2JPmi5YkY8N7Ttipxa4C2gXj6dQv2cB2ii1tE3pump', 'Pois': '6pGDy6GH4ZxvWqUP6xgsDC5biQCMLiNU7bSEcyeFpump'}
NM = {}
for l in open('/root/.hermes/cache/scratch/qinu/replay.jsonl'):
    d = json.loads(l); NM[d['mint']] = (d.get('k_nm') or '')
nm4 = M4.mint.map(NM).fillna('')
wave = (nm4.str.contains('warren|claude|quantuminu|pois|prian|fight') & (M4.ts >= 1796385600) & (M4.ts <= 1796391900)).to_numpy()
print('wave coins', int(wave.sum()))
out = {}
for var in ['ALL'] + sys.argv[1:]:
    m = tr.copy()
    if var != 'ALL':
        g = set(pd.read_parquet(f'{C}/gate_{var}.parquet').mint); m &= ~Mk.mint.isin(g).to_numpy()
    idx = np.flatnonzero(m)
    bst = lgb.train(P, lgb.Dataset(np.asarray(Xm[idx], dtype=np.float64), y[idx], feature_name=fs), num_boost_round=300)
    s = bst.predict(X4); c = bst.predict(X4, pred_contrib=True)
    o = {'rows': int(len(idx)), 'scores': {k: float(s[M4.mint.to_numpy() == v][0]) for k, v in COINS.items() if (M4.mint == v).any()},
         'q98_all_4dec': float(np.quantile(s, 0.98))}
    for k in KEY:
        j = fs.index(k); o[k] = {'all': float(c[:, j].mean())}
        if wave is not None: o[k]['wave'] = float(c[wave, j].mean())
        for nm, v in COINS.items():
            r = np.flatnonzero(M4.mint.to_numpy() == v)
            if len(r): o[k][nm] = float(c[r[0], j])
    out[var] = o
    print(var, 'train rows', len(idx), 'scores', {k: round(v, 4) for k, v in o['scores'].items()}, 'q98', round(o['q98_all_4dec'], 4), flush=True)
json.dump(out, open('/root/aiden-bot/research/facgate/param_clean.json', 'w'), indent=1)
print(f"\n{'input':16s} " + '  '.join(f'{v:>30s}' for v in out))
print(f"{'':16s} " + '  '.join(f'{"wave avg  QInu1   Pois":>30s}' for v in out))
for k in KEY:
    print(f'{k:16s} ' + '  '.join(f"{out[v][k].get('wave', np.nan):+9.4f} {out[v][k].get('QInu1', np.nan):+8.4f} {out[v][k].get('Pois', np.nan):+8.4f}" for v in out))
