"""Single-feature separation tables. eval_feats(F, cols, weighted) -> DataFrame.
Populations: BUSY = busy start, >= 8 SOL in the curve at slot 1 (4,113 coins, 19.5% rugs, 99.6% of all rugs), PICKS = F1 >= cut (top 2%, 354, 23.7% rugs).
AUC (direction-free shown as auc; >0.5 = higher value -> more rugs), AUC|F1 = AUC inside F1-score quintiles x SOL-in-curve terciles of BUSY (does it add
to what F1 already knows?), pick lift = rug rate of the picks in the feature's riskier 20% / all picks' rug rate, with those
picks' mean ret (did skipping them cost profit?). weighted=True for RPC-sample features (controls sampled: weight = 1/rate)."""
import pandas as pd, numpy as np
from sklearn.metrics import roc_auc_score
S = '/root/.hermes/cache/scratch/rugstudy'
def base():
    D = pd.read_parquet(f'{S}/coins.parquet', columns=['mint', 'rug', 'f1', 'top10', 'top2', 'ret', 'q90', 'f1_cut', 'live_n', 'live_net', 'gap', 's_rsr_sol'])
    D['busy8'] = D.s_rsr_sol >= 8
    return D
def weights(D):
    sm = pd.read_parquet(f'{S}/sample.parquet', columns=['mint', 'grp'])
    D = D.merge(sm, on='mint', how='left')
    w = pd.Series(np.nan, index=D.index)
    insm = D.grp.notna()
    for key, m in (('rug', D.rug), ('top2nr', (~D.rug) & D.top2), ('top10nr', (~D.rug) & D.top10 & ~D.top2),
                   ('b8nr', (~D.rug) & ~D.top10 & D.busy8), ('quiet', (~D.rug) & ~D.top10 & ~D.busy8)):
        n_all = m.sum(); n_s = (m & insm).sum()
        w[m & insm] = n_all / n_s if n_s else np.nan
    D['w'] = w
    return D
def _auc(y, x, w=None):
    ok = x.notna()
    if ok.sum() < 30 or y[ok].nunique() < 2: return np.nan
    return roc_auc_score(y[ok], x[ok].astype(float), sample_weight=None if w is None else w[ok])
def eval_feats(F, cols, weighted=False):
    b0 = base(); F = F[[c for c in F.columns if c == 'mint' or c not in b0.columns]]
    D = b0.merge(F, on='mint', how='left')
    if weighted:
        D = weights(D); D = D[D.w.notna()]
    W = D.w if weighted else None
    B = D[D.busy8]; P = D[D.top2]
    wb = B.w if weighted else None; wp = P.w if weighted else None
    B = B.assign(fq=pd.qcut(B.f1, 5, labels=False, duplicates='drop').astype(str) + '_' + pd.qcut(B.s_rsr_sol, 3, labels=False, duplicates='drop').astype(str))
    out = []
    for c in cols:
        x = D[c]
        cov_b = float(np.average(B[c].notna(), weights=wb)) if len(B) else np.nan
        a_b = _auc(B.rug, B[c], wb); a_p = _auc(P.rug, P[c], wp); a_all = _auc(D.rug, D[c], W)
        # AUC inside F1 quintiles (pair-weighted mean)
        num = den = 0.0
        for q, g in B.groupby('fq'):
            a = _auc(g.rug, g[c], g.w if weighted else None)
            if a == a:
                npair = g.rug.sum() * (~g.rug).sum(); num += a * npair; den += npair
        a_f = num / den if den else np.nan
        # pick lift: riskier 20% by direction of busy AUC
        lift = n_risk = rr = ret_r = ret_o = cap = np.nan
        pp = P[P[c].notna()]
        if len(pp) >= 30 and a_b == a_b:
            sgn = 1 if a_b >= 0.5 else -1
            v = sgn * pp[c].astype(float)
            thr = np.nanquantile(v, 0.8)
            risk = v >= thr
            if 0 < risk.sum() < len(pp):
                ww = pp.w if weighted else pd.Series(1.0, index=pp.index)
                rr = np.average(pp.rug[risk], weights=ww[risk]); base_r = np.average(pp.rug, weights=ww)
                lift = rr / base_r if base_r else np.nan; n_risk = float(ww[risk].sum())
                ret_r = np.average(pp.ret[risk], weights=ww[risk]); ret_o = np.average(pp.ret[~risk], weights=ww[~risk])
                cap = (ww[risk] * pp.rug[risk]).sum() / (ww * pp.rug).sum()
        out.append(dict(feat=c, auc_all=a_all, auc_busy=a_b, auc_busy_given_f1=a_f, auc_pick=a_p, cov_busy=cov_b,
                        pick_risk20_rug=rr, pick_lift=lift, pick_rugs_caught=cap, pick_risk20_ret=ret_r, pick_rest_ret=ret_o, n_risk=n_risk))
    A = pd.DataFrame(out); A['sep'] = (A.auc_busy_given_f1 - 0.5).abs()
    return A.sort_values('sep', ascending=False)
