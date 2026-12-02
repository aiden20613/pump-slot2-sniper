"""Copy of research/rugmem/eval.py (A options dropped, C10 only; variants base, F1 from rugmem/scores, G, H from creator/scores).
Grid: options x periods from the walk-forward scores (scores/<var>_s<seed>_<day>.parquet) + feats.parquet.

Options (each with weather pause OFF and ON; pause = skip while crash30 >= 0.054, the parquet's own crash30):
  base                  fp as live
  A<w>                  own-pick rug memory: skip if an earlier pick of this model/seed (score >= cut, paused or not)
                        with the same folded name OR the same folded symbol rugged (ret < -0.4) and its exit
                        (ts + 2 + secs) lies in [td - w, td), td = ts + 1
  C<w>                  any-launch rug memory: same with any earlier launch (gap excluded)
  F1 / F2               retrained fp + 16 fast rug-memory inputs (F2: + cp_* on the folded name key)
  F1+A<w>, F2+A<w>, F1+C<w>  combinations
P&L at 0.05 SOL a buy: sol = 0.05 * (ret + 0.006) - 0.0006.
Outputs: grid_runs.csv (per seed), grid.csv (seed mean + min/max), picks_all.parquet, cum_hourly.parquet.
"""
import glob, os, re, sys
import numpy as np, pandas as pd

R = '/root/aiden-bot/research/creator'; RM = '/root/aiden-bot/research/rugmem'
PER = {'VAL': ('2026-10-30', '2026-11-08'), 'TEST': ('2026-11-09', '2026-11-16'), 'RECENT': ('2026-11-17', '2026-11-22'),
       'ALL': ('2026-10-30', '2026-11-22')}
WIN = (10,)
def sol(r): return 0.05 * (r + 0.006) - 0.0006

X = pd.read_parquet(f'{RM}/feats.parquet')
X = X[~X.recreated].set_index('mint')
need = ['ts', 'ret', 'secs', 'crash30', 'k_nm', 'k_sy', 'vis_rug', 'nm_since_rug', 'sy_since_rug', 'nm_n60', 'sy_n60',
        'nm_rug60', 'sy_rug60', 'name', 'symbol']
X = X[need]

def own_mem(P, w):
    """P: all qualified picks of one run sorted by ts. True = skip."""
    skip = np.zeros(len(P), bool)
    ts = P.ts.to_numpy(); vr = P.vis_rug.to_numpy(); kn = P.k_nm.to_numpy(object); ks = P.k_sy.to_numpy(object)
    rug_idx = np.where(np.isfinite(vr))[0]; rts = ts[rug_idx]
    for i in range(len(P)):
        td = ts[i] + 1
        lo = np.searchsorted(rts, td - w * 60 - 200)
        for j in rug_idx[lo:]:
            if ts[j] >= ts[i]: break
            if td - w * 60 <= vr[j] < td and ((kn[i] and kn[j] == kn[i]) or (ks[i] and ks[j] == ks[i])):
                skip[i] = True; break
    return skip

def stats(x, per_days):
    x = x.sort_values('ts'); s = sol(x.ret.to_numpy()); y = np.cumsum(s)
    dd = float((y - np.maximum.accumulate(np.r_[0, y])[1:]).min()) if len(y) else 0.0
    dd = min(dd, 0.0)
    day = pd.Series(s, index=x.day.values).groupby(level=0).sum().reindex(per_days).fillna(0)
    rug = x.ret < -0.4
    rep = rug & ((x.nm_n60 > 0) | (x.sy_n60 > 0))
    return dict(buys_day=len(x) / len(per_days), sol_day=s.sum() / len(per_days), dd=dd, worst=day.min(),
                rugs=int(rug.sum()), rug_share=rug.mean() if len(x) else np.nan, rep_rugs=int(rep.sum()),
                pos_days=int((day > 0).sum()))

files = sorted(glob.glob(f'{RM}/scores/*.parquet') + glob.glob(f'{R}/scores/*.parquet'))
runs = {}
for f in files:
    v, s, d = re.match(r'.*/(\w+?)_s(\d+)_(\d{4}-\d\d-\d\d)\.parquet', f).groups()
    if os.environ.get('SEEDS') and s not in os.environ['SEEDS'].split(','): continue
    if v not in os.environ.get('VARS', 'base,F1,G,H').split(','): continue
    runs.setdefault((v, int(s)), []).append(f)
rows, picks = [], []
basesets = {}
for (v, seed), fl in sorted(runs.items()):
    if len(fl) < 24:
        print('incomplete', v, seed, len(fl)); continue
    S = pd.concat([pd.read_parquet(f) for f in fl])
    P = S[S.s >= S.cut].join(X, on='mint').sort_values('ts').reset_index(drop=True)
    paused = (P.crash30 >= 0.054).to_numpy()
    opts = {v: np.zeros(len(P), bool)}
    for w in WIN:
        opts[f'{v}+C{w}'] = ((P.nm_since_rug <= w) | (P.sy_since_rug <= w)).to_numpy()
    for o, sk in opts.items():
        for pz in (0, 1):
            keep = ~sk & ~(paused if pz else np.zeros(len(P), bool))
            K = P[keep]; name = o + (' +pause' if pz else '')
            picks.append(K[['mint', 'ts', 'day', 'ret']].assign(option=name, seed=seed))
            if o == 'base': basesets[(seed, pz)] = P[keep]
            for per, (a, b) in PER.items():
                pdays = [d for d in sorted(S.day.unique()) if a <= d <= b]
                Kp = K[(K.day >= a) & (K.day <= b)]
                rows.append(dict(option=name, model=v, pause=pz, seed=seed, period=per, **stats(Kp, pdays)))
R_ = pd.DataFrame(rows)
# vs baseline (same seed, same pause): baseline rugs avoided, baseline winners skipped, new picks
pk = pd.concat(picks, ignore_index=True)
cmp = []
for (o, seed), g in pk.groupby(['option', 'seed']):
    pz = int(o.endswith('+pause')); B = basesets.get((seed, pz))
    if B is None: continue
    for per, (a, b) in PER.items():
        Bp = B[(B.day >= a) & (B.day <= b)]; gp = g[(g.day >= a) & (g.day <= b)]
        out = Bp[~Bp.mint.isin(gp.mint)]; new = gp[~gp.mint.isin(Bp.mint)]
        rep = (out.ret < -0.4) & ((out.nm_n60 > 0) | (out.sy_n60 > 0))
        cmp.append(dict(option=o, seed=seed, period=per, dropped=len(out), dropped_rugs=int((out.ret < -0.4).sum()),
                        dropped_rep_rugs=int(rep.sum()), dropped_winners=int((out.ret > 0).sum()),
                        dropped_sol=float(sol(out.ret).sum()), added=len(new), added_rugs=int((new.ret < -0.4).sum())))
R_ = R_.merge(pd.DataFrame(cmp), on=['option', 'seed', 'period'], how='left')
R_.to_csv(f'{R}/grid_runs.csv', index=False)
pk.to_parquet(f'{R}/picks_all.parquet')
M = ['buys_day', 'sol_day', 'dd', 'worst', 'rugs', 'rug_share', 'rep_rugs', 'dropped_rugs', 'dropped_rep_rugs', 'dropped_winners',
     'dropped_sol', 'added', 'added_rugs']
G = R_.groupby(['option', 'period'])[M].mean()
G = G.join(R_.groupby(['option', 'period'])[['sol_day', 'dd']].agg(['min', 'max']).set_axis(
    ['sol_min', 'sol_max', 'dd_min', 'dd_max'], axis=1)).join(R_.groupby(['option', 'period']).seed.nunique().rename('seeds'))
G.reset_index().to_csv(f'{R}/grid.csv', index=False)
# hourly cumulative SOL (mean over seeds) for the chart
pk['h'] = (pk.ts // 3600) * 3600
hours = np.arange(pk.h.min(), pk.h.max() + 3600, 3600)
cum = {}
for o, g in pk.groupby('option'):
    per_seed = [pd.Series(sol(x.ret.to_numpy()), index=x.h.values).groupby(level=0).sum().reindex(hours).fillna(0).cumsum()
                for _, x in g.groupby('seed')]
    cum[o] = np.mean(per_seed, axis=0)
pd.DataFrame(cum, index=hours).to_parquet(f'{R}/cum_hourly.parquet')
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
for per in PER:
    print(f'\n== {per}')
    print(G.xs(per, level='period')[['seeds', 'buys_day', 'sol_day', 'sol_min', 'sol_max', 'dd', 'dd_min', 'dd_max', 'worst', 'rugs',
                                     'rug_share', 'rep_rugs', 'dropped_rep_rugs', 'dropped_winners', 'added_rugs']].round(3).to_string())
