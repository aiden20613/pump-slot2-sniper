"""Per-name buy caps / no-double-on-repeat for the LIVE F1 rule (score tiers), 4 seeds, TUNE 30 Oct-16 Nov, TEST 17-25 Nov.

Picks: rugwave walk-forward F1 scores (scores/F1_s<seed>_<day>.parquet, 30 Oct-25 Nov; same F1 harness as rugmem),
buy if s >= cut (yesterday's q98). Outcomes/names: rugwave/feats.parquet (built from pipeline/launches, same fold()
as rugmem/build.py; k_nm / k_sy = folded name / symbol). Cross-checked vs rugmem/picks_all.parquet (F1) for <= 23 Nov.
Causal: rules count only OUR earlier buys (ts strictly earlier or earlier in order), per seed, in time order.
  A  cap K/W:  skip if >= K of our buys with the same key in the last W min   (key: name | name-or-symbol)
  B  R:        if >= R of our buys with the same folded name in the last 60 min -> size multiplier capped at 1
  C  A + B.
P&L per buy at size s: s*(ret+0.006) - 0.0006. DD from 0 on the cumulative path (ts order) within each period.
Max-open-positions limit ignored (as in rugwave/rugmem).
"""
import glob, os, sys, re, itertools
import numpy as np, pandas as pd
R = '/root/aiden-bot/research'; O = '/root/.hermes/cache/scratch/namecap'; H = f'{R}/namecap'
os.makedirs(O, exist_ok=True)
EDGES = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MULT = np.array([0.5, 1, 1, 1, 2]); BASE = 0.0425
TUNE = ('2026-10-30', '2026-11-16'); TEST = ('2026-11-17', '2026-11-25')
SEEDS = [1, 2, 3, 4]

# fold() exactly as in rugmem/build.py (exec the CONF + fold block, so the code is not copied by hand)
src = open(f'{R}/rugmem/build.py', encoding='utf-8').read()
blk = src[src.index('CONF = {'):src.index('def ascii_key')]
import unicodedata; ns = {'unicodedata': unicodedata}; exec(blk, ns); fold = ns['fold']
assert fold('thаnkyoumеmеcoins') == 'thankyoumemecoins'

X = pd.read_parquet(f'{R}/rugwave/feats.parquet', columns=['mint', 'ts', 'order', 'recreated', 'name', 'symbol', 'k_nm', 'k_sy', 'ret'])
X = X[~X.recreated].drop(columns='recreated').set_index('mint')

def load(seed):
    fl = sorted(glob.glob(f'{R}/rugwave/scores/F1_s{seed}_*.parquet'))
    S = pd.concat([pd.read_parquet(f) for f in fl]); S = S[S.s >= S.cut]
    P = S.join(X, on='mint').sort_values(['ts', 'order']).reset_index(drop=True)
    return P

P = {s: load(s) for s in SEEDS}
# ---- checks ----
chk = []
P1 = P[1]; samp = P1.sample(min(3000, len(P1)), random_state=0)
chk.append(f'fold check: recomputed fold(name)==k_nm on {(samp.name.map(fold) == samp.k_nm).mean()*100:.2f}% of 3000 seed-1 picks; '
           f'fold(symbol)==k_sy {(samp.symbol.map(fold) == samp.k_sy).mean()*100:.2f}%')
PA = pd.read_parquet(f'{R}/rugmem/picks_all.parquet'); PA = PA[PA.option == 'F1']
for s in SEEDS:
    a = PA[PA.seed == s]; b = P[s][P[s].day <= a.day.max()]
    m = a.merge(b[['mint', 'ret']], on='mint', how='outer', suffixes=('_a', '_b'), indicator=True)
    both = m[m._merge == 'both']
    chk.append(f'seed {s}: picks_all F1 {len(a)} vs rugwave F1 {len(b)} (to {a.day.max()}): shared {len(both)}, '
               f'only picks_all {(m._merge=="left_only").sum()}, only rugwave {(m._merge=="right_only").sum()}, '
               f'ret equal {np.isclose(both.ret_a, both.ret_b, equal_nan=True).mean()*100:.2f}%')
chk.append('picks per seed ' + str({s: len(P[s]) for s in SEEDS}) + ', NaN ret ' + str({s: int(P[s].ret.isna().sum()) for s in SEEDS}))
chk.append('days ' + P1.day.min() + '..' + P1.day.max() + f' ({P1.day.nunique()})')
open(f'{O}/checks.txt', 'w').write('\n'.join(chk) + '\n'); print('\n'.join(chk), flush=True)

def simulate(Pd, K=None, W=None, keymode='nm', Rr=None):
    """returns keep (bool) and mult (float) arrays; counts only earlier kept buys."""
    n = len(Pd); ts = Pd.ts.to_numpy(np.int64); kn = Pd.k_nm.to_numpy(object); ks = Pd.k_sy.to_numpy(object)
    m = Pd.s.to_numpy() - Pd.cut.to_numpy(); mult = MULT[np.searchsorted(EDGES, m, 'left')].astype(float)
    keep = np.ones(n, bool); hist_n, hist_s = {}, {}   # key -> list of (ts, buy id)
    if K is None and Rr is None: return keep, mult
    for i in range(n):
        t = ts[i]
        def recent(h, k, w):
            if not k or k not in h: return set()
            return {j for (tt, j) in h[k] if t - tt <= w * 60}
        if K is not None:
            ids = recent(hist_n, kn[i], W)
            if keymode == 'nmsy': ids = ids | recent(hist_s, ks[i], W)
            if len(ids) >= K: keep[i] = False; continue
        if Rr is not None and len(recent(hist_n, kn[i], 60)) >= Rr: mult[i] = min(mult[i], 1.0)
        if kn[i]: hist_n.setdefault(kn[i], []).append((t, i))
        if ks[i]: hist_s.setdefault(ks[i], []).append((t, i))
    return keep, mult

VARS = {'D baseline': {}}
for K, W in itertools.product((2, 3, 5), (30, 60)):
    VARS[f'A cap{K}/{W}m name'] = dict(K=K, W=W)
    VARS[f'A cap{K}/{W}m name|sym'] = dict(K=K, W=W, keymode='nmsy')
for Rr in (1, 2): VARS[f'B nodouble R{Rr}'] = dict(Rr=Rr)
for K, W in itertools.product((2, 3, 5), (30, 60)):
    for Rr in (1, 2): VARS[f'C cap{K}/{W}m name + R{Rr}'] = dict(K=K, W=W, Rr=Rr)

def pstats(day, sol, ret, pdays):
    c = np.cumsum(sol); dd = float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
    d = pd.Series(sol).groupby(day).sum().reindex(pdays).fillna(0)
    return dict(sol_day=float(sol.sum()) / len(pdays), dd=dd, worst_day=float(d.min()), buys_day=len(sol) / len(pdays),
                rug_share=float((ret < -0.4).mean()) if len(ret) else np.nan)

rows, cum, trades = [], {}, []
base_sol = {}
for vn, kw in VARS.items():
    for s in SEEDS:
        Pd = P[s]; keep, mult = simulate(Pd, **kw)
        ret = Pd.ret.to_numpy(); size = BASE * mult
        sol_all = size * (ret + 0.006) - 0.0006
        if vn == 'D baseline': base_sol[s] = sol_all.copy()
        bs = base_sol[s]
        if vn == 'D baseline' or s == 1 or True:
            trades.append(pd.DataFrame(dict(variant=vn, seed=s, mint=Pd.mint, ts=Pd.ts, day=Pd.day, k_nm=Pd.k_nm, ret=ret,
                                            bought=keep, size=np.where(keep, size, 0.0), sol=np.where(keep, sol_all, 0.0), base_sol=bs)))
        for per, (a, b) in (('TUNE', TUNE), ('TEST', TEST)):
            pm = ((Pd.day >= a) & (Pd.day <= b)).to_numpy(); pdays = sorted(Pd.day[pm].unique())
            k = pm & keep
            st = pstats(Pd.day.values[k], sol_all[k], ret[k], pdays)
            rem = pm & ~keep; chg = pm & keep & (sol_all != bs)
            st.update(removed_share=rem.sum() / pm.sum(), removed_sol_day=bs[rem].sum() / len(pdays),
                      removed_rug_share=float((ret[rem] < -0.4).mean()) if rem.any() else np.nan,
                      removed_mean_pct=float(np.nanmean(ret[rem]) * 100) if rem.any() else np.nan,
                      resized_share=chg.sum() / pm.sum(), resized_delta_day=(sol_all[chg] - bs[chg]).sum() / len(pdays))
            rows.append(dict(variant=vn, seed=s, period=per, **st))
        cum[(vn, s)] = pd.Series(np.where(keep, sol_all, 0.0), index=Pd.ts.values)
    print('done', vn, flush=True)

G = pd.DataFrame(rows); G.to_csv(f'{O}/grid_runs.csv', index=False)
T = pd.concat(trades); T.to_parquet(f'{O}/trades.parquet')
agg = dict(sol_day=('sol_day', 'mean'), dd=('dd', 'mean'), dd_worst_seed=('dd', 'min'), worst_day=('worst_day', 'mean'),
           buys_day=('buys_day', 'mean'), rug_share=('rug_share', 'mean'), removed_share=('removed_share', 'mean'),
           removed_sol_day=('removed_sol_day', 'mean'), removed_rug_share=('removed_rug_share', 'mean'),
           removed_mean_pct=('removed_mean_pct', 'mean'), resized_share=('resized_share', 'mean'),
           resized_delta_day=('resized_delta_day', 'mean'))
A = G.groupby(['variant', 'period']).agg(**agg).reset_index()
Wd = A.pivot(index='variant', columns='period'); Wd.columns = [f'{p}_{v}' for v, p in Wd.columns]; Wd = Wd.reset_index()
# per-seed TEST DD wins vs baseline
bd = G[(G.variant == 'D baseline')].set_index(['seed', 'period']).dd
G['dd_better'] = G.apply(lambda r: r.dd > bd[(r.seed, r.period)] + 1e-12, axis=1)
wins = G.groupby(['variant', 'period']).dd_better.sum().unstack(); wins.columns = [f'{c}_dd_seeds_better' for c in wins.columns]
Wd = Wd.merge(wins.reset_index(), on='variant')
Wd = Wd.sort_values(['TEST_dd', 'TEST_sol_day'], ascending=[False, False])
cols = ['variant'] + [f'{p}_{v}' for p in ('TEST', 'TUNE') for v in agg] + ['TEST_dd_seeds_better', 'TUNE_dd_seeds_better']
Wd[cols].to_csv(f'{O}/grid.csv', index=False); Wd[cols].to_csv(f'{H}/grid.csv', index=False)

# hourly cumulative mean over seeds
t0 = min(P[s].ts.min() for s in SEEDS); t1 = max(P[s].ts.max() for s in SEEDS)
hrs = np.arange((t0 // 3600) * 3600, (t1 // 3600 + 2) * 3600, 3600)
C = {vn: np.mean([cum[(vn, s)].groupby((cum[(vn, s)].index // 3600) * 3600).sum().reindex(hrs).fillna(0).cumsum().values
                  for s in SEEDS], axis=0) for vn in VARS}
pd.DataFrame(C, index=hrs).to_parquet(f'{O}/cum_hourly.parquet')
pd.set_option('display.width', 250)
print(Wd[cols].round(3).to_string())
