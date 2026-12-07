"""Stage 2: gate coverage (% of all SOL launches gated, per period and per day) and how gated coins do (avg ret, rug%, TP%),
for every single sign/threshold; also on BASE seed-1 picks (V1F ALL retrain, q98 line, no cap) and factory-label capture.
-> stage2_signs.csv, stage2_daily.csv"""
import numpy as np, pandas as pd, sys
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import *
G = load_g(); G['per'] = G.day.map(per_of); G = G[G.per.notna() | (G.day >= '2026-10-23')]
G['rug'] = G.ret < -0.4; G['tp'] = G.ret >= 0.28
S = load_scores('ALL', 1); Y = picks_rule(S, G); pk = set(Y.mint)
G['pick'] = G.index.isin(pk)
rows, daily = [], []
for name in SIGNS:
    if SIGNS[name][0] not in G: continue
    gm = gate(G, name)
    for per in PER:
        K = G[G.per == per]; g = gm[K.index].to_numpy()
        ok = np.isfinite(K.ret.to_numpy()); P = K[K.pick]; gp = gm[P.index].to_numpy()
        lab = K.broad.notna().to_numpy()
        rows.append(dict(sign=name, per=per, gated_pct=100 * g.mean(),
                         g_ret=100 * K.ret[g & ok].mean(), g_rug=100 * K.rug[g & ok].mean(), g_tp=100 * K.tp[g & ok].mean(),
                         c_ret=100 * K.ret[~g & ok].mean(), c_rug=100 * K.rug[~g & ok].mean(), c_tp=100 * K.tp[~g & ok].mean(),
                         fac_recall=100 * g[lab & (K.broad == 1).to_numpy()].mean() if lab.any() else np.nan,
                         fac_prec=100 * (K.broad[g & lab] == 1).mean() if (g & lab).any() else np.nan,
                         picks_gated_pct=100 * gp.mean() if len(P) else np.nan,
                         gp_ret=100 * P.ret[gp].mean(), gp_rug=100 * P.rug[gp].mean(), gp_tp=100 * P.tp[gp].mean(),
                         cp_ret=100 * P.ret[~gp].mean(), cp_rug=100 * P.rug[~gp].mean(), cp_tp=100 * P.tp[~gp].mean()))
    dd_ = G.assign(g=gm).groupby('day').g.mean() * 100
    daily.append(dd_.rename(name))
O = pd.DataFrame(rows); O.round(2).to_csv(f'{R}/stage2_signs.csv', index=False)
D = pd.concat(daily, axis=1)
lab = G.groupby('day').agg(launches=('ret', 'size'), fac_label_pct=('fac', lambda x: 100 * x.mean()), broad_pct=('broad', lambda x: 100 * x.mean()),
                           rug_pct=('rug', lambda x: 100 * x.mean()))
D = lab.join(D); D.round(2).to_csv(f'{R}/stage2_daily.csv')
pd.set_option('display.width', 260); pd.set_option('display.max_rows', 500); pd.set_option('display.max_columns', 30)
print(O.round(1).to_string(index=False))
