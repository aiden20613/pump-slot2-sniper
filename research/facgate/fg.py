"""facgate shared helpers: gate signs, gate rules, score loading, live-rule sim (= research/traps/common.py sim), period stats."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/traps')
from common import cap_keep, dd, MULT, LIVE, BASE, PER          # noqa: F401  (live tiers/edges, max-5 cap)
R = '/root/aiden-bot/research/facgate'; C = f'{R}/cache'
T4END = 1796391262                      # 4 Dec covered to ~13:34 UTC (paper outcomes end 13:44 minus 10 min)
NDAYS = {'TUNE': 18, 'TEST': 9, 'NEW': 6, 'D2-4': 2 + (T4END - 1796342400) / 86400}
DAYS = pd.date_range('2026-10-30', '2026-12-04').strftime('%Y-%m-%d').tolist()

def per_of(d):
    for p, (a, b) in PER.items():
        if a <= d <= b: return p

def load_g():
    G = pd.read_parquet(f'{C}/gfeat.parquet')
    if os.path.exists(f'{C}/det_s1.parquet'):
        P = pd.read_parquet(f'{C}/det_s1.parquet').drop_duplicates('mint').set_index('mint').p
        G['dp'] = G.mint.map(P)
    G['broad'] = G.broad.astype(float); G.loc[G.day == '2026-12-04', ['broad', 'fac']] = np.nan
    G = G[~((G.day == '2026-12-04') & (G.ts > T4END))]
    return G.set_index('mint')

# single signs: name -> (column, op, threshold)
SIGNS = {}
for n in (1, 2, 3, 5): SIGNS[f'NM1h{n}'] = ('nm1h', n)
for n in (2, 3, 5, 10): SIGNS[f'NM6h{n}'] = ('nm6h', n)
for n in (2, 3, 5): SIGNS[f'SY1h{n}'] = ('sy1h', n)
for n in (2, 3, 5, 10): SIGNS[f'DEV6h{n}'] = ('dev6h', n)
for n in (2, 3, 5): SIGNS[f'DEV1h{n}'] = ('dev1h', n)
for n in (25, 50, 100, 200): SIGNS[f'LAY1h{n}'] = ('lay1h', n)
for n in (25, 50, 100): SIGNS[f'FULL1h{n}'] = ('full1h', n)
for n in (1, 2, 3, 5): SIGNS[f'OV1h{n}'] = ('ov1h', n)
for n in (1, 2, 3): SIGNS[f'OVR1h{n}'] = ('ovr1h', n)
for x in (0.3, 0.5, 0.7, 0.9): SIGNS[f'MB{int(x*100)}'] = ('mb', x)
SIGNS['TRAPT'] = ('trapT', 1); SIGNS['TRAPL'] = ('trapL', 1)
for x in (0.1, 0.2, 0.3): SIGNS[f'DP{int(x*100)}'] = ('dp', x)
FAMILY = {'NM1h': 'name', 'NM6h': 'name', 'SY1h': 'name', 'DEV6h': 'devbuy', 'DEV1h': 'devbuy', 'LAY1h': 'tool', 'FULL1h': 'tool',
          'OV1h': 'wallets', 'OVR1h': 'wallets', 'MB': 'bundle', 'TRAPT': 'trap', 'TRAPL': 'trap', 'DP': 'detector'}

def gate(G, rule):
    """rule = 'A' or 'A|B|C' (OR of signs). returns boolean Series over G.index"""
    m = np.zeros(len(G), bool)
    for s in rule.split('|'):
        c, t = SIGNS[s]; v = G[c].to_numpy(float)
        m |= np.nan_to_num(v, nan=-1) >= t
    return pd.Series(m, index=G.index)

def load_scores(var, seed):
    out = []
    for d in DAYS:
        f = f'{C}/scores/{var}_s{seed}_{d}.parquet'
        if os.path.exists(f): out.append(pd.read_parquet(f).assign(tday=d))
    return pd.concat(out, ignore_index=True) if out else None

def picks_rule(S, G, gm=None, line='q98', fixed=None):
    """S = scores file rows (which D/L, tday). gm = gated mask Series (None = no gate). Gated coins get no score/never bought.
    line: 'q98' of LAST scores over (clean if gm else all) launches; 'old' = q98 over ALL launches but gated skipped; fixed value."""
    rows = []
    for d, g in S.groupby('tday'):
        Dg = g[g.which == 'D']; Lg = g[g.which == 'L']
        if gm is not None:
            gl = gm.reindex(Lg.mint, fill_value=False).to_numpy(bool); gd = gm.reindex(Dg.mint, fill_value=False).to_numpy(bool)
        else: gl = np.zeros(len(Lg), bool); gd = np.zeros(len(Dg), bool)
        if fixed is not None: cut = fixed
        elif line == 'old': cut = float(np.quantile(Lg.s, 0.98))
        else: cut = float(np.quantile(Lg.s[~gl], 0.98))
        k = Dg[(Dg.s.to_numpy() >= cut) & ~gd]
        rows.append(k.assign(cut=cut))
    Y = pd.concat(rows, ignore_index=True)
    Y = Y[Y.mint.isin(G.index)]
    Y = Y.join(G[['ts', 'ret', 'secs', 'broad', 'fac']], on='mint')
    Y = Y[np.isfinite(Y.ret)].copy(); Y['secs'] = Y.secs.fillna(120); Y['m1'] = Y.s - Y.cut
    Y['tier'] = np.searchsorted(LIVE, Y.m1.to_numpy(), 'left')
    return Y.sort_values('ts', kind='stable').reset_index(drop=True)

def sim(Y):
    Y = Y.copy(); Y['size'] = BASE * MULT[Y.tier.to_numpy()]
    Y = Y[cap_keep(Y.ts.to_numpy(float), Y.secs.to_numpy(float))].copy()
    Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006; Y['rug'] = Y.ret < -0.4; Y['tp'] = Y.ret >= 0.28
    Y['per'] = Y.tday.map(per_of)
    return Y

def stats(Y, per, base=None):
    K = Y[Y.per == per]; nd = NDAYS[per]
    d = dict(sol_day=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()), sol=K.sol.sum(), buys_day=len(K) / nd,
             rug=100 * K.rug.mean() if len(K) else np.nan, fac_share=100 * K.broad.mean() if K.broad.notna().any() else np.nan,
             tp=100 * K.tp.mean() if len(K) else np.nan)
    if base is not None:
        B = base[base.per == per]
        new = K[~K.mint.isin(B.mint)]; gone = B[~B.mint.isin(K.mint)]
        d.update(good_gained=int(new.tp.sum()), new_buys=len(new), new_sol=new.sol.sum(),
                 fac_blocked=int((gone.broad == 1).sum()), gone_buys=len(gone), gone_sol=gone.sol.sum())
    return d
