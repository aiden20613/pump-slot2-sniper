import pandas as pd, numpy as np, sys
sys.path.insert(0, '/root/aiden-bot/research/rugstudy'); import ev
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
S = '/root/.hermes/cache/scratch/rugstudy'
F = pd.read_parquet(f'{S}/rpc_feats.parquet')
for c in ('k_age_s', 'k_last_gap_s', 'k_fund_gap_s'): F['log_' + c] = np.log10(F[c].clip(lower=0) + 1)
F['k_fresh'] = (F.k_prior_n <= 2).astype(float).where(F.k_prior_n.notna())
F['k_fund_2s'] = (F.k_fund_gap_s <= 5).astype(float).where(F.k_fund_gap_s.notna())
cols = [c for c in F.columns if c != 'mint' and F[c].dtype.kind in 'fiub' and F[c].nunique() > 1]
A = ev.eval_feats(F, cols, weighted=True)
A.to_csv(f'{S}/sep_rpc.csv', index=False)
print(A.round(3).to_string())
D = ev.weights(ev.base().merge(F, on='mint', how='left')); D = D[D.w.notna()]
B = D[D.top10]
for c, bins in (('k_prior_n', [-1, 0, 1, 2, 5, 20, 99, 100]), ('k_fund_gap_s', [-2, 2, 5, 30, 300, 3600, 1e9]), ('k_fund_sol', [-1, 0.01, 0.5, 1.2, 3, 10, 1e5])):
    t = B.assign(b=pd.cut(B[c], bins)).groupby('b', observed=True).apply(lambda g: pd.Series(dict(n=g.w.sum(), rug=np.average(g.rug, weights=g.w), ret=np.average(g.ret, weights=g.w))))
    print(c); print(t.round(3).to_string())
