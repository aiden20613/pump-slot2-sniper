"""Hub limit N chosen on TUNE only: one model per N (FP + lk_* from link_<N>), trained on days < 30 Oct (seed 1, paper PARAMS),
scored on TUNE days (30 Oct - 16 Nov); each TUNE day buys its own top 2% (proxy for the q98 line), no cap.
Metric: TUNE SOL/day at 0.05 and max DD of the buy sequence. usage: python tune_hub.py N1 N2 ... (FP baseline = 'none')"""
import json, sys, os
import numpy as np, pandas as pd, lightgbm as lgb
S = '/root/aiden-bot/research/fplink/cache'
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2, seed=1)
Xm = np.load(f'{S}/X.npy', mmap_mode='r')
Mk = pd.read_parquet(f'{S}/meta.parquet', columns=['mint', 'day', 'ts', 'ret', 'lid'])
day = Mk.day.to_numpy(); y = np.clip(Mk.ret.to_numpy(), -1, 1)
itr = np.nonzero(day < '2026-10-30')[0]; ite = np.nonzero((day >= '2026-10-30') & (day <= '2026-11-16'))[0]
def maxdd(x):
    c = np.concatenate([[0.0], np.cumsum(x)]); return float((c - np.maximum.accumulate(c)).min())
N = sys.argv[1]
if N == 'none':
    fs = FP; A = np.asarray(Xm[itr]); B = np.asarray(Xm[ite])
else:
    LK = pd.read_parquet(f'{S}/link_{N}.parquet').set_index('lid'); LKC = [c for c in LK.columns if c.startswith('lk_')]
    LX = LK.reindex(Mk.lid.to_numpy())[LKC].to_numpy(np.float64)
    fs = FP + LKC; A = np.hstack([Xm[itr], LX[itr]]); B = np.hstack([Xm[ite], LX[ite]])
m = lgb.train(PARAMS, lgb.Dataset(A, y[itr], feature_name=fs), num_boost_round=300)
p = m.predict(B)
T = Mk.iloc[ite].assign(s=p)
T = T[T.s >= T.groupby('day').s.transform(lambda x: x.quantile(0.98))].sort_values('ts')
pnl = 0.05 * (T.ret + 0.006) - 0.0006
imp = pd.Series(m.feature_importance('gain'), fs); lkimp = imp[[c for c in fs if c.startswith('lk_')]]
print(json.dumps(dict(N=N, sol_day=round(pnl.sum() / T.day.nunique(), 4), dd=round(maxdd(pnl.to_numpy()), 3), buys=len(T),
                      rug=round(100 * (T.ret < -0.4).mean(), 1), lk_gain_share=round(lkimp.sum() / imp.sum(), 3),
                      top=lkimp.sort_values(ascending=False).head(5).round(0).to_dict())), flush=True)
