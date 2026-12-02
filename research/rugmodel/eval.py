"""Rug-model options on F1's actual picks (score >= cut = yesterday's q98), live tier sizing, 4 seeds.

Size = 0.0425 x [0.5,1,1,1,2][searchsorted(EDGES, s - cut, 'left')]; P&L per buy = size*(ret+0.006) - 0.0006.
Options:
  base                      live F1 rule
  R1                        namecap B: >= 1 of OUR earlier buys with the same folded name in the last 60 min -> no double
  C10 / C30                 rugmem C: skip if an earlier launch with the same folded name OR symbol rugged and its exit
                            (ts + 2 + secs) is in [td - w min, td), td = ts + 1
  <v> VETO x                skip if P(rug) >= x
  <v> HALF x                size x0.5 if P(rug) >= x
  <v> NODBL x               multiplier capped at 1 if P(rug) >= x
  <v> VETO|burst x          skip if P(rug) >= x AND >= 2 earlier same-name-or-symbol launches in the last 10 min
                            (>= 3 copies incl. this one); same for HALF|burst
  x = fixed 0.2/0.3/0.4/0.5/0.6, or tq80/tq90/tq95 = that quantile of P(rug) over the seed's TUNE candidates (2-16 Nov)
P(rug) exists from 2 Nov; before that every option = base. DD from 0 on each period's cumulative path (ts order).
Outputs scratch/rugmodel: grid_runs.csv, grid.csv, trades.parquet (chosen options), cum_hourly.parquet
"""
import glob, os, itertools
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/rugmodel'; H = '/root/aiden-bot/research/rugmodel'
EDGES = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MULT = np.array([0.5, 1, 1, 1, 2]); BASE = 0.0425
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TUNE2-16': ('2026-11-02', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-26'), 'TEST17-25': ('2026-11-17', '2026-11-25')}
SEEDS = [int(x) for x in os.environ.get('SEEDS', '1,2,3,4').split(',')]
VARS = os.environ.get('VARS', 'full,nowal,burstlab,f1in').split(',')

C = pd.read_parquet(f'{S}/cands.parquet')
R = pd.read_parquet(f'{S}/rm_feats.parquet', columns=['mint', 'nm_c10', 'sy_c10'])
F = pd.read_parquet(f'{S}/feats.parquet', columns=['mint', 'ts', 'order', 'recreated', 'k_nm', 'k_sy', 'ret', 'secs', 'vis_rug', 'name'])
F = F[~F.recreated].drop(columns='recreated')
# any-launch rug list for C10/C30
rugs = F[np.isfinite(F.vis_rug)][['ts', 'order', 'k_nm', 'k_sy', 'vis_rug']]

def c_mem(P, w):
    skip = np.zeros(len(P), bool)
    byn = {k: g.vis_rug.to_numpy() for k, g in rugs.groupby('k_nm') if k}
    bys = {k: g.vis_rug.to_numpy() for k, g in rugs.groupby('k_sy') if k}
    for i, (kn, ks, t) in enumerate(zip(P.k_nm, P.k_sy, P.ts)):
        td = t + 1
        for dct, k in ((byn, kn), (bys, ks)):
            if k and k in dct:
                v = dct[k]
                if ((v >= td - w * 60) & (v < td)).any(): skip[i] = True; break
    return skip

def r1_mult(P, mult):
    out = mult.copy(); last = {}
    hist = {}
    for i, (kn, t) in enumerate(zip(P.k_nm, P.ts)):
        if kn:
            h = [x for x in hist.get(kn, []) if t - x <= 3600]
            if len(h) >= 1: out[i] = min(out[i], 1.0)
            h.append(t); hist[kn] = h
    return out

def pstats(day, sol, ret, pdays):
    c = np.cumsum(sol); dd = float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
    d = pd.Series(sol).groupby(day).sum().reindex(pdays).fillna(0)
    return dict(sol_day=float(sol.sum()) / len(pdays), dd=dd, worst_day=float(d.min()), buys_day=len(sol) / len(pdays),
                rug_share=float((ret < -0.4).mean()) if len(ret) else np.nan)

rows, cum, trades = [], {}, []
KEEP_TRADES = set(os.environ.get('TRADES', '').split('|'))
for seed in SEEDS:
    P = C[(C.seed == seed) & C.pick].merge(F, on='mint', how='left').merge(R, on='mint', how='left')
    P = P.sort_values(['ts', 'order']).reset_index(drop=True)
    ret = P.ret.to_numpy(); m = P.s.to_numpy() - P.cut.to_numpy()
    mult0 = MULT[np.searchsorted(EDGES, m, 'left')].astype(float)
    burst = ((P.nm_c10.fillna(0) >= 2) | (P.sy_c10.fillna(0) >= 2)).to_numpy()
    OPT = {'base': (np.ones(len(P), bool), mult0)}
    OPT['R1 no-double repeat name 1h'] = (np.ones(len(P), bool), r1_mult(P, mult0))
    for w in (10, 30): OPT[f'C{w} rug memory'] = (~c_mem(P, w), mult0)
    for vn in VARS:
        fp = f'{S}/preds/{vn}_s{seed}.parquet'
        if not os.path.exists(fp): continue
        Q = pd.read_parquet(fp)
        pp = P[['mint']].merge(Q[Q.pick][['mint', 'p']], on='mint', how='left').p.to_numpy()
        tc = Q[Q.cand & (Q.day <= PER['TUNE'][1])].p
        th = {f'{x:g}': x for x in (0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6)}
        th.update({f'tq{int(q*100)}': tc.quantile(q) for q in (0.8, 0.9, 0.95)})
        print('seed', seed, vn, 'TUNE-candidate quantile thresholds', {k: round(v, 3) for k, v in th.items() if k.startswith('tq')}, flush=True)
        hi_all = {k: np.nan_to_num(pp, nan=-1) >= x for k, x in th.items()}
        for k, hi in hi_all.items():
            OPT[f'{vn} VETO {k}'] = (~hi, mult0)
            OPT[f'{vn} HALF {k}'] = (np.ones(len(P), bool), np.where(hi, mult0 * 0.5, mult0))
            OPT[f'{vn} NODBL {k}'] = (np.ones(len(P), bool), np.where(hi, np.minimum(mult0, 1.0), mult0))
            OPT[f'{vn} VETO|burst {k}'] = (~(hi & burst), mult0)
            OPT[f'{vn} HALF|burst {k}'] = (np.ones(len(P), bool), np.where(hi & burst, mult0 * 0.5, mult0))
            OPT[f'{vn} VETO {k} + R1'] = (~hi, OPT['R1 no-double repeat name 1h'][1])
        P[f'p_{vn}'] = pp
    base_sol = BASE * mult0 * (ret + 0.006) - 0.0006
    for on, (keep, mult) in OPT.items():
        sol = BASE * mult * (ret + 0.006) - 0.0006
        for per, (a, b) in PER.items():
            pm = ((P.day >= a) & (P.day <= b)).to_numpy(); pdays = sorted(P.day[pm].unique())
            k = pm & keep
            st = pstats(P.day.values[k], sol[k], ret[k], pdays)
            rem = pm & ~keep; chg = pm & keep & (mult != mult0)
            st.update(removed_day=rem.sum() / len(pdays), removed_net_day=base_sol[rem].sum() / len(pdays),
                      removed_rug_share=float((ret[rem] < -0.4).mean()) if rem.any() else np.nan,
                      resized_day=chg.sum() / len(pdays), resized_delta_day=(sol[chg] - base_sol[chg]).sum() / len(pdays))
            rows.append(dict(option=on, seed=seed, period=per, **st))
        cum[(on, seed)] = pd.Series(np.where(keep, sol, 0.0), index=P.ts.values)
        if on in KEEP_TRADES or on == 'base':
            trades.append(pd.DataFrame(dict(option=on, seed=seed, mint=P.mint, ts=P.ts, day=P.day, name=P.name, k_nm=P.k_nm,
                                            s=P.s, cut=P.cut, ret=ret, bought=keep, mult=mult, sol=np.where(keep, sol, 0.0),
                                            base_sol=base_sol, **{c: P[c] for c in P.columns if c.startswith('p_')})))
    print('seed', seed, 'options', len(OPT), flush=True)

G = pd.DataFrame(rows); G.to_csv(f'{S}/grid_runs.csv', index=False)
pd.concat(trades).to_parquet(f'{S}/trades.parquet')
agg = dict(sol_day=('sol_day', 'mean'), dd=('dd', 'mean'), dd_worst_seed=('dd', 'min'), worst_day=('worst_day', 'mean'),
           buys_day=('buys_day', 'mean'), rug_share=('rug_share', 'mean'), removed_day=('removed_day', 'mean'),
           removed_net_day=('removed_net_day', 'mean'), removed_rug_share=('removed_rug_share', 'mean'),
           resized_day=('resized_day', 'mean'), resized_delta_day=('resized_delta_day', 'mean'), seeds=('seed', 'nunique'))
A = G.groupby(['option', 'period']).agg(**agg).reset_index()
W = A.pivot(index='option', columns='period'); W.columns = [f'{p}_{v}' for v, p in W.columns]; W = W.reset_index()
bd = G[G.option == 'base'].set_index(['seed', 'period']).dd
G['dd_better'] = [r.dd > bd[(r.seed, r.period)] + 1e-12 for r in G.itertuples()]
wins = G.groupby(['option', 'period']).dd_better.sum().unstack(); wins.columns = [f'{c}_dd_seeds_better' for c in wins.columns]
W = W.merge(wins.reset_index(), on='option').sort_values(['TEST_dd', 'TEST_sol_day'], ascending=[False, False])
W.to_csv(f'{S}/grid.csv', index=False); W.to_csv(f'{H}/grid.csv', index=False)
t0 = min(c.index.min() for c in cum.values()); t1 = max(c.index.max() for c in cum.values())
hrs = np.arange((t0 // 3600) * 3600, (t1 // 3600 + 2) * 3600, 3600)
opts = sorted(set(k[0] for k in cum))
CU = {o: np.mean([cum[(o, s)].groupby((cum[(o, s)].index // 3600) * 3600).sum().reindex(hrs).fillna(0).cumsum().values
                  for s in SEEDS if (o, s) in cum], axis=0) for o in opts}
pd.DataFrame(CU, index=hrs).to_parquet(f'{S}/cum_hourly.parquet')
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 40)
show = ['option', 'TEST_sol_day', 'TEST_dd', 'TEST_dd_worst_seed', 'TEST_worst_day', 'TEST_buys_day', 'TEST_rug_share',
        'TEST_removed_day', 'TEST_removed_net_day', 'TUNE_sol_day', 'TUNE_dd', 'TUNE_dd_worst_seed', 'TEST17-25_sol_day', 'TEST17-25_dd']
print(W[show].head(40).round(3).to_string())
print(W[W.option.isin(['base', 'R1 no-double repeat name 1h', 'C10 rug memory', 'C30 rug memory'])][show].round(3).to_string())
