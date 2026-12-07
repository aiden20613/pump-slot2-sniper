"""link_f1fac detector ACCURACY per period (SIMULATED walk-forward P, each day's own model).
Per detector variant x seed x period:
  all launches : AUC (factory label), precision / recall at P >= 0.2 and 0.3
  F1 picks     : (launches F1 seed k would pick: s >= q98 line) AUC, share of the picks' rugs (ret < -0.4) caught, share of
                 good picks (ret >= +0.29 = hit the +30% take-profit) blocked, factory share caught, share of picks blocked
env SEEDS FROM TO SUF DETS -> acc_<SUF>.csv"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/link_f1fac')
from ev_lf import model_scores, det_p, per_of, D0, PER, C  # noqa: E402
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]; SUF = os.environ.get('SUF', 's1')
DETS = os.environ.get('DETS', 'OLD,LK,LX,LT').split(',')

def auc(y, p):
    y = np.asarray(y, bool); p = np.asarray(p, float)
    if y.all() or (~y).all(): return np.nan
    r = pd.Series(p).rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

rows = []
for k in SEEDS:
    F = model_scores('F1', k)
    pk = set(F[F.s >= F.cut].mint) if F is not None else set()
    for v in DETS:
        fs = [f'{C}/det/{v}_s{k}_{d}.parquet' for d in D0]
        if not all(os.path.exists(f) for f in fs): print('incomplete', v, k); continue
        T = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        T['per'] = T.day.map(per_of)
        for per in list(PER) + ['ALL']:
            b = T if per == 'ALL' else T[T.per == per]
            if not len(b): continue
            r = dict(det=v, seed=k, per=per, n=len(b), fac_rate=b.fac.mean(), auc=auc(b.fac > 0, b.p))
            for t in (0.2, 0.3):
                hit = b.p >= t
                r[f'prec{t}'] = (b.fac[hit] > 0).mean() if hit.any() else np.nan
                r[f'rec{t}'] = (hit[b.fac > 0]).mean()
            q = b[b.mint.isin(pk) & b.ret.notna()]
            r['picks'] = len(q); r['pick_auc'] = auc(q.fac > 0, q.p); r['pick_rug_auc'] = auc(q.ret < -0.4, q.p)
            for t in (0.2, 0.3):
                h = q.p >= t
                r[f'blk{t}'] = h.mean(); r[f'rugcaught{t}'] = h[q.ret < -0.4].mean(); r[f'goodblk{t}'] = h[q.ret >= 0.29].mean()
                r[f'faccaught{t}'] = h[q.fac > 0].mean()
            rows.append(r)
pd.DataFrame(rows).to_csv(f'/root/aiden-bot/research/link_f1fac/acc_{SUF}.csv', index=False)
print(pd.DataFrame(rows).round(3).to_string())
