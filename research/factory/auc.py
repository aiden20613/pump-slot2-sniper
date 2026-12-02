"""AUC of the factory detector (target = factory rug) on F1 picks (s >= cut) and on F1 top-10% candidates, per period and seed,
vs the F1 score itself (low score = factory) and the generic rug classifier P(rug) (rc.py). -> auc.csv, STAGE_1 (AUC part)"""
import os, sys, numpy as np, pandas as pd
F = '/root/.hermes/cache/scratch/factory'; O = '/root/aiden-bot/research/factory'
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-11-28'), 'D28': ('2026-11-28', '2026-11-28'),
       'TUNE2': ('2026-11-13', '2026-11-20'), 'TEST2': ('2026-11-21', '2026-11-28')}
def auc(y, s):
    ok = np.isfinite(s) & np.isfinite(y); y = y[ok]; s = s[ok]
    if y.sum() == 0 or y.sum() == len(y): return np.nan
    r = pd.Series(s).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
rows = []
DETS = os.environ.get('DETS', 'busy_full,top10_full,busy_nonew,top10_nonew').split(',')
for dn in DETS + ['rc']:
    for s in (1, 2, 3, 4):
        f = f'{F}/rc/F1_rcT_s{s}.parquet' if dn == 'rc' else f'{F}/det/{dn}_s{s}.parquet'
        if not os.path.exists(f): continue
        D = pd.read_parquet(f)
        if dn == 'rc':
            B = pd.read_parquet(f'{F}/det/{DETS[0]}_s{s}.parquet')[['mint', 's', 'cut', 'fac']]
            D = B.merge(D[['mint', 'p']], on='mint', how='left')
        for per, (a, b) in PER.items():
            for grp in ('picks', 'top10'):
                K = D[(D.day >= a) & (D.day <= b)] if 'day' in D else D
                if dn == 'rc':
                    K = D.merge(pd.read_parquet(f'{F}/det/{DETS[0]}_s{s}.parquet')[['mint', 'day']], on='mint')
                    K = K[(K.day >= a) & (K.day <= b)]
                if grp == 'picks': K = K[K.s >= K.cut]
                y = (K.fac == 1).to_numpy(float); y[K.fac.isna().to_numpy()] = np.nan
                rows.append(dict(det=dn, seed=s, per=per, grp=grp, n=len(K), fac_rate=np.nanmean(y), auc=auc(y, K.p.to_numpy(float)),
                                 auc_f1=auc(y, -K.s.to_numpy(float))))
A = pd.DataFrame(rows); A.to_csv(f'{O}/auc.csv', index=False)
M = A.groupby(['det', 'grp', 'per']).agg(n=('n', 'mean'), fac=('fac_rate', 'mean'), auc=('auc', 'mean'), auc_min=('auc', 'min'), auc_f1=('auc_f1', 'mean')).round(3)
print(M.to_string())
open(f'{O}/auc.txt', 'w').write(M.to_string() + '\n')
