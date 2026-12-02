"""AUC of P(rug) per variant/seed on TUNE (2-16 Nov) and TEST (17-26 Nov) candidates and on picks; vs F1 score alone.
Also feature importance (mean gain share over all daily models, TEST days) of the full model; wallet-feature share."""
import glob, os
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/rugmodel'
def auc(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, float); ok = ~np.isnan(p); y, p = y[ok], p[ok]
    if y.sum() == 0 or (~y).sum() == 0: return np.nan
    r = pd.Series(p).rank().to_numpy(); return (r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())
C = pd.read_parquet(f'{S}/cands.parquet')
rows = []
for f in sorted(glob.glob(f'{S}/preds/*.parquet')):
    Q = pd.read_parquet(f); vn = Q.variant.iloc[0]; seed = Q.seed.iloc[0]
    Q = Q[Q.okres].merge(C[C.seed == seed][['mint', 's', 'cut']], on='mint')
    for per, (a, b) in (('TUNE', ('2026-11-02', '2026-11-16')), ('TEST', ('2026-11-17', '2026-11-26'))):
        q = Q[(Q.day >= a) & (Q.day <= b)]
        for sub, qq in (('cands', q[q.cand]), ('picks', q[q.pick])):
            rows.append(dict(variant=vn, seed=seed, period=per, set=sub, n=len(qq), rugs=int(qq.rug.sum()),
                             auc=auc(qq.rug, qq.p), auc_F1score_raw=auc(qq.rug, qq.s), auc_margin_raw=auc(qq.rug, qq.s - qq.cut)))
A = pd.DataFrame(rows); A.to_csv(f'{S}/auc_runs.csv', index=False)
print(A.groupby(['set', 'period', 'variant'])[['n', 'rugs', 'auc', 'auc_F1score_raw']].mean().round(3).to_string())
I = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/imp/full_s*.parquet')])
I = I[I.day >= '2026-11-17'].groupby('feat').gain.mean().sort_values(ascending=False)
I.to_csv(f'{S}/importance_full.csv')
grp = lambda c: 'wallet' if (c.startswith('fw_') or c == 'eb_n') else ('F1 score/margin' if c in ('s', 'margin') else
      ('name burst/creator' if c.startswith(('nm_c', 'nm_v', 'nm_first', 'nm_bait', 'nm_last', 'nm_since_vis', 'sy_c', 'sy_v', 'sy_first', 'dev_same'))
       else ('F1 fast rug memory' if c[:3] in ('nm_', 'sy_') else 'F1 fp inputs')))
G = I.groupby(I.index.map(grp)).sum().sort_values(ascending=False)
print('\nTop 20 (full, TEST-day models, gain share):'); print((I.head(20) * 100).round(2).to_string())
print('\nGain by group (%):'); print((G * 100).round(1).to_string())
