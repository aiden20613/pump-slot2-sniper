"""Evaluate the newest SOL families on NON-SOL launches (live recipe): nightly walk-forward scores (pred.py / spec.py), buy line
from YESTERDAY's ESTABLISHED non-SOL rows (q98) or the family's fixed line, only ESTABLISHED quotes bought, live exit ret
(+30/-20/120 s at end of slot 2, SOL-eq, fees in ret), max 5 open (slot freed at ts + 0.5 + secs).
P&L per buy at size z: z*(ret+0.006) - 0.00066 (nonsol-exits convention). 'flat' = 0.05 every buy (headline);
'tier' = family sizing: 0.05 x 0.5/1/1/1/2 by margin over the line (live edges 0.0065/0.0155/0.0292/0.0549), traps D caps 2x -> 1x.
Swap scenarios (flat): s1 = -0.0005 SOL per trade; s2 = 0.5% per leg (0.05*0.005 + 0.05*(1+ret)*0.005).
usage: eval.py TAG  -> runs_<TAG>.csv, legs_<TAG>.parquet, table_<TAG>.txt"""
import os, sys, json, glob, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); import fg
sys.path.insert(0, '/root/aiden-bot/research/traps'); from common import cap_keep, dd, MULT, LIVE
NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'
TAG = sys.argv[1] if len(sys.argv) > 1 else 'x'
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-24'), 'EXT': ('2026-11-25', '2026-11-29')}
NDAYS = {'TUNE': 18, 'TEST': 8, 'EXT': 5, 'T+E': 13}
def per_of(d):
    for p, (a, b) in PER.items():
        if a <= d <= b: return p
Z = 0.05; FIXC = 0.00066
M = pd.read_parquet(f'{C}/MA.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs', 'nonsol', 'established', 'crash', 'qgroup'])
M = M[M.nonsol & (M.day >= '2026-10-29')].drop_duplicates('mint').set_index('mint')
EST = M.established.fillna(False).astype(bool)
GF = pd.read_parquet(f'{C}/gfeat.parquet').set_index('mint')
M['fac'] = GF.fac.reindex(M.index); M['broad'] = GF.broad.reindex(M.index)
P = pd.read_parquet(f'{C}/pit.parquet', columns=['mint', 'early_sol', 'n_past', 'm_ret', 'same_n24'])
TRAP = set(P[(P.n_past >= 10) & (P.m_ret <= -0.4)].mint); FSF = set(P[(P.same_n24 >= 5) & (P.early_sol >= 0.01)].mint)
GATES = {}
def gmask(src, rule):
    k = (src, rule)
    if k not in GATES:
        G = GF.copy(); d = pd.read_parquet(f'{C}/det_{src}_DET.parquet', columns=['mint', 'p']).drop_duplicates('mint').set_index('mint').p
        G['dp'] = G.index.map(d)
        GATES[k] = fg.gate(G, rule.replace('+', '|'))
    return GATES[k]
def load(ser, k):
    f = f'{C}/scores/{ser}_s{k}.parquet'
    return pd.read_parquet(f) if os.path.exists(f) else None

def picks(S, gm=None, line='q98', fixed=None, q=0.98):
    rows = []
    for d, g in S.groupby('tday'):
        Dg = g[g.which == 'D']; Lg = g[g.which == 'L']
        Lg = Lg[EST.reindex(Lg.mint, fill_value=False).to_numpy()]
        gl = gm.reindex(Lg.mint, fill_value=False).to_numpy(bool) if gm is not None else np.zeros(len(Lg), bool)
        gd = gm.reindex(Dg.mint, fill_value=False).to_numpy(bool) if gm is not None else np.zeros(len(Dg), bool)
        if fixed is not None: cut = fixed
        elif line == 'old': cut = float(np.quantile(Lg.s, q)) if len(Lg) else np.inf
        else: cut = float(np.quantile(Lg.s[~gl], q)) if (~gl).sum() else np.inf
        k = Dg[(Dg.s.to_numpy() >= cut) & ~gd & EST.reindex(Dg.mint, fill_value=False).to_numpy()]
        rows.append(k.assign(cut=cut))
    Y = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=['mint', 'tday', 's', 'cut'])
    Y = Y.join(M[['ts', 'ret', 'secs', 'crash', 'fac', 'broad', 'qgroup']], on='mint')
    Y = Y[np.isfinite(Y.ret.astype(float))].copy(); Y['secs'] = Y.secs.fillna(120); Y['m1'] = Y.s - Y.cut
    Y['tier'] = np.searchsorted(LIVE, Y.m1.to_numpy(float), 'left'); Y['side'] = 'main'
    return Y

def sim(Y, no2x=None, spec_mult=None):
    Y = Y.sort_values('ts', kind='stable').reset_index(drop=True)
    Y = Y[cap_keep(Y.ts.to_numpy(float), Y.secs.to_numpy(float))].copy()
    mult = MULT[Y.tier.to_numpy()]
    if no2x is not None: mult = np.where(Y.mint.isin(no2x).to_numpy() & (mult > 1.5), 1.0, mult)
    if spec_mult is not None: mult = np.where(Y.side.to_numpy() == 'spec', spec_mult, mult)
    r = Y.ret.to_numpy(float)
    fl = np.where(Y.side.to_numpy() == 'spec', spec_mult if spec_mult is not None else 1.0, 1.0) * Z
    Y['sol'] = fl * (r + 0.006) - FIXC
    Y['sol_s1'] = Y.sol - 0.0005; Y['sol_s2'] = Y.sol - fl * 0.005 - fl * (1 + r) * 0.005
    Y['sol_tier'] = Z * mult * (r + 0.006) - FIXC
    Y['per'] = Y.tday.map(per_of)
    return Y

def stats(Y, per):
    K = Y[Y.per == per]; nd = NDAYS[per]
    if per == 'T+E': K = Y[Y.per.isin(['TEST', 'EXT'])]; nd = 13
    daily = K.groupby('tday').sol.sum()
    return dict(buys_day=len(K) / nd, pct_buy=100 * K.ret.mean() if len(K) else np.nan, sol_day=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()),
                worst_day=daily.min() if len(daily) else 0.0, crash=100 * K.crash.mean() if len(K) else np.nan,
                fac=100 * (K.fac == 1).mean() if len(K) else np.nan, broad=100 * (K.broad == 1).mean() if len(K) else np.nan,
                s1_day=K.sol_s1.sum() / nd, s2_day=K.sol_s2.sum() / nd, tier_day=K.sol_tier.sum() / nd, tier_dd=dd(K.sol_tier.to_numpy()))

G5 = 'DP20+MB50+TRAPT+OVR1h3+NM6h10'; M3 = 'DP20+MB50+TRAPT'
def variants(src, k):
    V = {}
    S = load(f'{src}_ALL', k)
    if S is not None:
        V['V1F base q98'] = ('-', sim(picks(S)))
        V['facgate FIX25'] = ('facgate', sim(picks(S, fixed=0.025)))
        g5 = gmask(src, G5)
        V['facgate AFIX_G5'] = ('facgate', sim(picks(S, g5, fixed=0.025)))
        V['facgate FILT_G5'] = ('facgate', sim(picks(S, g5, line='old')))
        V['facgate RECUT_G5'] = ('facgate', sim(picks(S, g5)))
        V['(info) real model G5 q99.9'] = ('-', sim(picks(S, g5, q=0.999)))
        V['traps D_T10_40'] = ('traps', sim(picks(S), no2x=TRAP))
        g3 = gmask(src, M3)
        f = f'{C}/spec_{src}_SPEC_s{k}.parquet'
        if os.path.exists(f):
            SP = pd.read_parquet(f); SP = SP[SP.mint.isin(M.index)]
            for x in (1.0, 0.5):
                A = picks(S, g3)
                B = picks(SP, None); B['side'] = 'spec'; B['tier'] = 1
                B = B[g3.reindex(B.mint, fill_value=False).to_numpy()]
                V[f'facspec RS_M3_q98_x{x:g}'] = ('facspec', sim(pd.concat([A, B], ignore_index=True), spec_mult=x))
    S = load(f'{src}_TRB', k)
    if S is not None:
        V['traps B+D_FS'] = ('traps', sim(picks(S), no2x=FSF))
        V['traps B'] = ('traps', sim(picks(S)))
    S = load(f'{src}_RWD', k)
    if S is not None:
        V['rwfix D@25'] = ('rwfix', sim(picks(S, fixed=0.025)))
        V['rwfix D'] = ('rwfix', sim(picks(S)))
    S = load(f'{src}_SHUF', k)
    if S is not None:
        V['LEAK shuffled-y V1F q98'] = ('-', sim(picks(S)))
        V['LEAK shuffled-y FIX25'] = ('-', sim(picks(S, fixed=0.025)))
        V['LEAK shuffled-y AFIX_G5'] = ('-', sim(picks(S, gmask(src, G5), fixed=0.025)))
        # the fixed 0.025 line buys nothing on a shuffled model (scores ~0): rate-matched control = same gate, top 0.1% / 0.5% line
        V['LEAK shuffled-y G5 q99.9'] = ('-', sim(picks(S, gmask(src, G5), q=0.999)))
        V['LEAK shuffled-y G5 q99.5'] = ('-', sim(picks(S, gmask(src, G5), q=0.995)))
    return V

def base_nonsol():
    """non-SOL BASE = nonsol-exits current-exit picks (fixed src, tp30_sl20_120, q98) B and C, re-simulated with our cap/sizing"""
    p = pd.read_parquet('/root/aiden-bot/research/nonsol-exits/picks.parquet')
    p = p[(p.src == 'fixed') & (p.rule == 'tp30_sl20_120') & (p.q == 'q98') & p.variant.isin(['B', 'C'])]
    out = {}
    for (v, s), g in p.groupby(['variant', 'seed']):
        Y = g.rename(columns={'day': 'tday'}).copy()
        Y = Y.join(M[['crash', 'fac', 'broad']], on='mint'); Y['tier'] = 1; Y['side'] = 'main'
        out[(f'non-SOL BASE {v} q98 (nonsol-exits)', s)] = sim(Y)
    return out

if __name__ == '__main__':
    rows, legs = [], []
    SRCS = os.environ.get('SRCS', 'S,N,P').split(','); SEEDS = [int(x) for x in os.environ.get('SEEDS', '1,2').split(',')]
    for src in SRCS:
        for k in SEEDS:
            for name, (fam, Y) in variants(src, k).items():
                legs.append(Y[['mint', 'tday', 'ts', 'ret', 'sol', 'sol_tier', 'side', 'crash', 'fac', 'per']].assign(var=name, fam=fam, src=src, seed=k))
                for per in list(PER) + ['T+E']: rows.append(dict(var=name, fam=fam, src=src, seed=k, per=per, **stats(Y, per)))
    for (name, s), Y in base_nonsol().items():
        legs.append(Y[['mint', 'tday', 'ts', 'ret', 'sol', 'sol_tier', 'side', 'crash', 'fac', 'per']].assign(var=name, fam='BASE', src='-', seed=s))
        for per in list(PER) + ['T+E']: rows.append(dict(var=name, fam='BASE', src='-', seed=s, per=per, **stats(Y, per)))
    R = pd.DataFrame(rows); R.to_csv(f'{NM}/runs_{TAG}.csv', index=False)
    L = pd.concat(legs, ignore_index=True); L.to_parquet(f'{NM}/legs_{TAG}.parquet')
    A = R.groupby(['fam', 'var', 'src', 'per']).agg(n_seeds=('seed', 'nunique'), buys_day=('buys_day', 'mean'), pct_buy=('pct_buy', 'mean'),
                                                     sol_day=('sol_day', 'mean'), sol_min=('sol_day', 'min'), sol_max=('sol_day', 'max'),
                                                     dd=('dd', 'mean'), dd_worst=('dd', 'min'), worst_day=('worst_day', 'min'), crash=('crash', 'mean'),
                                                     fac=('fac', 'mean'), broad=('broad', 'mean'), s1_day=('s1_day', 'mean'), s2_day=('s2_day', 'mean'),
                                                     tier_day=('tier_day', 'mean'), tier_dd=('tier_dd', 'mean')).reset_index()
    A.to_csv(f'{NM}/agg_{TAG}.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 1000)
    W = A.pivot_table(index=['fam', 'var', 'src'], columns='per', values=['sol_day', 'dd_worst']).round(3)
    open(f'{NM}/table_{TAG}.txt', 'w').write(A.round(3).to_string(index=False) + '\n\n' + W.to_string() + '\n')
    print(W.to_string())
