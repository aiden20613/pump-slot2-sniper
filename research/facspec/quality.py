"""Specialist quality on gated coins per period: AUC (TP = ret >= +28% vs not; and rug vs not), top-decile TP% / rug% (per day top
10% of gated coins by score), vs V1F ALL score and clean V1F score on the same coins; training rows per day; importance top 15;
4 Dec wave copies (Quantum Inu vs Pois etc.).  usage: quality.py GATE FSET SEEDS(comma)  -> quality_<GATE>_<FSET>.txt"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import load_g, gate, per_of, PER, C as GC
R2 = '/root/aiden-bot/research/facspec'; C2 = f'{R2}/cache'
GATE, FSET = sys.argv[1], sys.argv[2]; SEEDS = [int(s) for s in sys.argv[3].split(',')]
G = load_g()
def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = pd.Series(s).rank().to_numpy(); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def other(var, seed):
    out = []
    for d in pd.date_range('2026-10-30', '2026-12-04').strftime('%Y-%m-%d'):
        for base in (GC, C2):
            f = f'{base}/scores/{var}_s{seed}_{d}.parquet'
            if os.path.exists(f): out.append(pd.read_parquet(f).query('which == "D"')[['mint', 's']]); break
    return pd.concat(out).drop_duplicates('mint').set_index('mint').s if out else None
lines = []
def P(m=''): lines.append(m); print(m, flush=True)
for s in SEEDS:
    SP = pd.read_parquet(f'{C2}/spec/{GATE}_{FSET}_s{s}.parquet').query('which == "D"').set_index('mint')
    SP = SP.join(G[['ts', 'ret', 'k_nm', 'k_sy']]); SP = SP[np.isfinite(SP.ret)]
    SP['v1f'] = SP.index.map(other('ALL', s)); cl = other(f'C_{GATE}', s)
    SP['clean'] = SP.index.map(cl) if cl is not None else np.nan
    SP['tp'] = SP.ret >= 0.28; SP['rug'] = SP.ret < -0.4; SP['per'] = SP.tday.map(per_of)
    P(f'=== {GATE} {FSET} seed {s}: gated coins with outcome, per period ===')
    P(f"{'period':6s} {'n':>6s} {'n/day':>6s} {'TP%':>5s} {'rug%':>5s} | {'AUC_tp spec/V1F/clean':>24s} | {'AUC_rug spec/V1F':>17s} | top10%/day by spec: TP% rug% avg ret | by V1F: TP% rug% avg ret")
    for per in PER:
        K = SP[SP.per == per]
        if not len(K): continue
        top = K.groupby('tday', group_keys=False).apply(lambda g: g[g.s >= g.s.quantile(0.9)])
        topv = K.groupby('tday', group_keys=False).apply(lambda g: g[g.v1f >= g.v1f.quantile(0.9)])
        nd = K.tday.nunique()
        P(f"{per:6s} {len(K):6d} {len(K)/nd:6.0f} {100*K.tp.mean():5.1f} {100*K.rug.mean():5.1f} | {auc(K.tp, K.s):.3f} / {auc(K.tp, K.v1f):.3f} / {auc(K.tp, K.clean) if K.clean.notna().all() else np.nan:.3f}"
          f"   | {auc(K.rug, K.s):.3f} / {auc(K.rug, K.v1f):.3f}  | {100*top.tp.mean():5.1f} {100*top.rug.mean():5.1f} {top.ret.clip(-1,1).mean():+.3f}"
          f"         | {100*topv.tp.mean():5.1f} {100*topv.rug.mean():5.1f} {topv.ret.clip(-1,1).mean():+.3f}")
    I = pd.read_csv(f'{C2}/spec/info_{GATE}_{FSET}_s{s}.csv'); I['per'] = I.tday.map(per_of)
    P('training rows (gated coins of days < LAST) per period: ' + ', '.join(f"{p} {int(g.train_rows.min())}-{int(g.train_rows.max())} (gated/day {g.gated_D.mean():.0f})" for p, g in I.groupby('per', sort=False)))
    if s == SEEDS[0]:
        imp = pd.read_csv(f'{C2}/spec/imp_{GATE}_{FSET}_s{s}.csv').head(15)
        P('importance top 15 (4 Dec model, gain share): ' + ', '.join(f'{r.input} {100*r.share:.1f}%' for r in imp.itertuples()))
        a, b = 1796342400 + 11 * 3600, 1796342400 + 12.75 * 3600
        W = SP[(SP.ts >= a) & (SP.ts < b)].copy()
        wv = W.k_nm.isin(['warrencurrency', 'claudeofficial', 'quantuminu', 'fight']) | W.k_nm.str.contains('pois') | W.k_sy.isin(['pois', 'prian'])
        W = W[wv]
        SPL = pd.read_parquet(f'{C2}/spec/{GATE}_{FSET}_s{s}.parquet').query('which == "L" and tday == "2026-12-04"')
        cuts = {q: SPL.s.quantile(q) for q in (0.98, 0.95, 0.9)}
        P(f"4 Dec wave copies gated by {GATE} (11:00-12:45 UTC): {len(W)}; spec lines q98/q95/q90 = {cuts[0.98]:.4f}/{cuts[0.95]:.4f}/{cuts[0.9]:.4f}")
        W['name'] = np.where(W.k_sy.isin(['pois', 'prian']) | W.k_nm.str.contains('pois'), 'pois/prian', W.k_nm)
        for nm, g in W.groupby('name'):
            P(f"  {nm:16s} n {len(g):2d} TP {int(g.tp.sum()):2d} rug {int(g.rug.sum()):2d} | mean spec score TP copies {g[g.tp].s.mean():+.4f} vs others {g[~g.tp].s.mean():+.4f}"
              f" | above q95: {int((g.s >= cuts[0.95]).sum())} (TP {int(g[g.s >= cuts[0.95]].tp.sum())}, rug {int(g[g.s >= cuts[0.95]].rug.sum())})")
        P(f"  all wave: AUC_tp spec {auc(W.tp, W.s):.3f} vs V1F {auc(W.tp, W.v1f):.3f}")
        Q = W[W.name.isin(['quantuminu', 'pois/prian'])].sort_values('ts')
        for r in Q.itertuples():
            P(f"    {pd.Timestamp(r.ts, unit='s').strftime('%H:%M:%S')} {r.name:11s} ret {r.ret:+.2f} spec {r.s:+.4f} V1F {r.v1f:+.4f}")
    P()
open(f'{R2}/quality_{GATE}_{FSET}.txt', 'w').write('\n'.join(lines) + '\n')
