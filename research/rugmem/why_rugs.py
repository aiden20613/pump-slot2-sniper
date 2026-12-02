# Why does fp score repeat-name rugs high? SHAP-style contributions (LightGBM pred_contrib) on Nov 21-22 launches.
import json, numpy as np, pandas as pd, lightgbm as lgb, collections
meta = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']
FE = meta['features']
bst = lgb.Booster(model_file='/root/aiden-bot/models/fp.txt')
D = pd.concat([pd.read_parquet(f'/root/aiden-bot/pipeline/launches/2026-11-{d}.parquet', columns=FE + ['mint', 'ts', 'name', 'symbol', 'ret', 'gap']) for d in (21, 22)])
D = D[~D.gap.fillna(False)].sort_values('ts').reset_index(drop=True)
D['score'] = bst.predict(D[FE], num_threads=2)
cut = np.quantile(D.score, 0.98)
D['key'] = D.name.fillna('').str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
# same-name launches in the previous 10 min; and whether one of them had already rugged visibly
ts = D.ts.to_numpy(); key = D.key.to_numpy(); ret = D.ret.to_numpy()
prev10 = np.zeros(len(D), int); prevrug = np.zeros(len(D), int)
last = collections.defaultdict(list)
for i in range(len(D)):
    q = [j for j in last[key[i]] if ts[i] - ts[j] <= 600] if key[i] else []
    prev10[i] = len(q); prevrug[i] = sum(1 for j in q if ret[j] < -0.4)
    if key[i]: last[key[i]] = q + [i]
D['prev10'] = prev10; D['prevrug10'] = prevrug
P = D[D.score >= cut].copy()
P['grp'] = np.where((P.ret < -0.4) & (P.prev10 > 0), 'repeat-name rug', np.where(P.ret < -0.4, 'other rug', np.where(P.ret > 0.2, 'winner (>+20%)', 'flat')))
print(f'Nov 21-22: {len(D)} launches, picks (top 2%) {len(P)}, cutoff {cut:+.4f}')
print(P.grp.value_counts().to_dict())
print('mean score by group:', P.groupby('grp').score.mean().round(4).to_dict())
C = bst.predict(P[FE], pred_contrib=True, num_threads=2)
C = pd.DataFrame(C[:, :-1], columns=FE, index=P.index)
top = C[P.grp == 'repeat-name rug'].mean().sort_values(ascending=False)
print('\ninputs pushing repeat-name rugs UP (mean contribution, vs winners):')
win = C[P.grp == 'winner (>+20%)'].mean()
for f in top.index[:12]:
    print(f'  {f:16s} rug {top[f]:+.4f}  winner {win[f]:+.4f}   median value rug {P.loc[P.grp=="repeat-name rug", f].median():.4g}  winner {P.loc[P.grp=="winner (>+20%)", f].median():.4g}  all launches {D[f].median():.4g}')
print('\ncopy-name inputs on repeat-name rugs (median): cp_n_15m', P.loc[P.grp=='repeat-name rug','cp_n_15m'].median(), 'cp_crash_1h', P.loc[P.grp=='repeat-name rug','cp_crash_1h'].median(),
      '| same name launched before within 10 min:', P.loc[P.grp=='repeat-name rug','prev10'].median(), '| of which rugged already (known only after reveal):', P.loc[P.grp=='repeat-name rug','prevrug10'].mean().round(2))
ex = P[P.grp == 'repeat-name rug'].sort_values('ts').head(0)
for k in ('Vampaganda', 'The Last Otter'):
    e = D[D.name.fillna('').str.contains(k, case=False)].sort_values('ts')
    if len(e):
        print(f'\n{k}:'); print(e[['ts', 'score', 'ret', 'prev10', 'prevrug10', 's_rsr_sol', 'n_buyers01', 'w_mean', 'cp_n_15m', 'cp_crash_1h']].assign(pick=e.score >= cut).round(4).to_string(index=False))
