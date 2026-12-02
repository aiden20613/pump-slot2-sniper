import pandas as pd, numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
S = '/root/.hermes/cache/scratch/rugstudy'
D = pd.read_parquet(f'{S}/beh.parquet'); R = D[D.rug].copy()
F = pd.DataFrame(index=R.index)
for r in ('creator', 'b01', 'late', 'unbought'): F[r] = R[f'h_crash_share_{r}'].fillna(0)
F['lt_stop'] = np.log1p(R.h_t_stop); F['bait'] = np.clip(R.h_peak_before_stop_x, 0.8, 1.6)
F['l_sellers'] = np.log1p(R.h_crash_n_sellers); F['top1'] = R.h_crash_top_seller_share.fillna(1)
F['b01_10s'] = R.h_b01_sold_share_10s.fillna(0); F['l_unb'] = np.log1p(R.h_n_unbought_sellers)
X = StandardScaler().fit_transform(F)
for k in range(3, 9):
    km = KMeans(k, n_init=20, random_state=1).fit(X); print(k, round(silhouette_score(X, km.labels_), 3))
k = int(__import__('os').environ.get('K', '5'))
km = KMeans(k, n_init=20, random_state=1).fit(X); R['cl'] = km.labels_
print(F.assign(cl=R.cl, n=1).groupby('cl').agg({**{c: 'median' for c in F.columns}, 'n': 'sum'}).round(2))
print(R.groupby('cl')[['h_t_stop', 'h_peak_before_stop_x', 'h_crash_n_sellers', 'dev_sol', 's_rsr_sol', 'n_buyers01', 'top10', 'live_n']].agg(['median']).round(2))
print(R.groupby('cl').live_n.sum(), R.groupby('cl').live_net.sum().round(3))
R[['mint', 'cl']].to_parquet(f'{S}/km.parquet')
