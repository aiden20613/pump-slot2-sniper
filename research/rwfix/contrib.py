"""Input effects (LightGBM pred_contrib) on Quantum Inu #1 and Pois (4 Dec), day-4-Dec models of seed 1 (trained by wf_rw.py on
days < 3 Dec, as the live nightly).  usage: contrib.py VAR [VAR...]  (BASE = all 146 live inputs; needs cache/model_<VAR>_s1_2026-12-04.txt)"""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
T = '/root/aiden-bot/research/traps/cache'; C = '/root/aiden-bot/research/rwfix/cache'
fs = json.load(open(f'{T}/cols_l.json'))
MINTS = {'Quantum Inu #1': '2ZRTyzCdD8tHMcvi9YAjRQQ3yVyWdz48aiSWGWRmpump', 'Pois': '6pGDy6GH4ZxvWqUP6xgsDC5biQCMLiNU7bSEcyeFpump'}
X4 = np.load(f'{T}/X1204.npy')[:, :len(fs)]; M4 = pd.read_parquet(f'{T}/M1204.parquet')
RX = pd.read_parquet(f'{C}/rwx.parquet'); RX4 = RX[RX.day == '2026-12-04'].reset_index(drop=True)
assert (RX4.mint.to_numpy() == M4.mint.to_numpy()).all()
O = pd.read_parquet(f'{T}/out_1204.parquet').drop_duplicates('mint').set_index('mint')
RWC = ['rw_max_1h', 'rw_max_6h', 'rw_n3_1h', 'rw_ret_6h', 'rw_crash_6h', 'w_mean', 'w_min', 'w_max', 'w_known']
rows = []
for var in sys.argv[1:]:
    m = lgb.Booster(model_file=f'{C}/model_{var}_s1_2026-12-04.txt'); names = m.feature_name()
    S = pd.read_parquet(f'{C}/scores/{var}_s1_2026-12-04.parquet') if var != 'BASE' else None
    sc = pd.read_parquet(f'{C}/scores/{var}_s1_2026-12-04.parquet')
    cut = float(np.quantile(sc[sc.which == 'L'].s, 0.98))
    for lab, mt in MINTS.items():
        i = np.nonzero(M4.mint.to_numpy() == mt)[0]
        if not len(i): print('missing', lab); continue
        i = i[0]
        v = np.array([X4[i, fs.index(n)] if n in fs else RX4.loc[i, n] for n in names], float)
        c = m.predict(v[None, :], pred_contrib=True)[0]; s = c.sum()
        top = sorted(zip(names, v, c[:-1]), key=lambda x: -abs(x[2]))
        rw = [(n, x, cc) for n, x, cc in zip(names, v, c[:-1]) if n.startswith(('rw', 'own_', 're_')) or n in RWC]
        print(f'\n{var} | {lab}  score {s:.4f}  line(q98) {cut:.4f}  margin {s - cut:+.4f}  ret {O.ret.get(mt, np.nan):+.2f}')
        print('  repeat-wallet / wallet inputs:', '; '.join(f'{n}={x:.3f} -> {cc:+.4f}' for n, x, cc in rw))
        print('  top 6 inputs:', '; '.join(f'{n}={x:.3g} -> {cc:+.4f}' for n, x, cc in top[:6]))
        for n, x, cc in rw: rows.append(dict(var=var, coin=lab, input=n, value=x, contrib=cc, score=s, cut=cut))
pd.DataFrame(rows).to_csv('/root/aiden-bot/research/rwfix/contrib.csv', index=False)
