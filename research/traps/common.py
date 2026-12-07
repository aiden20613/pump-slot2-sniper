"""Shared helpers: universe, outcomes, V1F picks, live-rule sim, trap flags."""
import os, glob, json, heapq, numpy as np, pandas as pd
R = '/root/aiden-bot/research/traps'; C = f'{R}/cache'
F1 = '/root/aiden-bot/research/f1fix/cache'
MULT = np.array([0.5, 1, 1, 1, 2]); LIVE = np.array([0.0065, 0.0155, 0.0292, 0.0549]); BASE = 0.0425
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'),
       'D2-4': ('2026-12-02', '2026-12-04')}
GRID = [(n, r) for n in (5, 10, 20) for r in (-0.3, -0.4, -0.5)]          # mean own ret (last 20 known, clipped +-1) <= r
LGRID = [(n, s) for n in (5, 10, 20) for s in (0.6, 0.75)]               # share of last 20 own results <= -40% >= s

def per_of(day):
    for p, (a, b) in PER.items():
        if a <= day <= b: return p
    return None

def outcomes():
    """mint -> day, ts, ret, secs, s_rsr_sol for all SOL launches (learner tables to 3 Dec, paper outcomes for 4 Dec)."""
    M = pd.read_parquet(f'{C}/ML.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs', 's_rsr_sol'])
    f4 = f'{C}/out_1204.parquet'
    if os.path.exists(f4): M = pd.concat([M, pd.read_parquet(f4)], ignore_index=True)
    return M.drop_duplicates('mint').set_index('mint')

def cap_keep(ts, secs, k=5):
    keep = np.ones(len(ts), bool); h = []
    for i in range(len(ts)):
        t = ts[i] + 0.5
        while h and h[0] <= t: heapq.heappop(h)
        if len(h) >= k: keep[i] = False; continue
        heapq.heappush(h, ts[i] + 0.5 + secs[i])
    return keep

def dd(x):
    c = np.cumsum(x); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0

def scores(var, seed, days):
    out = []
    for d in days:
        f = f'{C}/scores/{var}_s{seed}_{d}.parquet'
        if not os.path.exists(f) and var == 'V1F': f = f'{F1}/scores/V1F_s{seed}_{d}.parquet'
        if os.path.exists(f): out.append(pd.read_parquet(f, columns=['mint', 'day', 's', 'cut']))
    return pd.concat(out, ignore_index=True).drop_duplicates('mint').set_index('mint') if out else None

def picks(S, M):
    Y = S[S.s >= S.cut].join(M[['ts', 'ret', 'secs']], how='inner')
    Y = Y[np.isfinite(Y.ret)].copy(); Y['secs'] = Y.secs.fillna(120); Y['m1'] = Y.s - Y.cut
    Y['tier'] = np.searchsorted(LIVE, Y.m1.to_numpy(), 'left')
    return Y.reset_index().sort_values('ts', kind='stable').reset_index(drop=True)

def sim(Y, skip=None, no2x=None):
    """live rule: tiers 0.5/1/1/1/2 x 0.0425 by margin, max 5 open, sol = size*(ret+0.006)-0.0006; skip/no2x boolean masks."""
    Y = Y.copy(); mult = MULT[Y.tier.to_numpy()]
    if no2x is not None: mult = np.where(no2x & (mult > 1.5), 1.0, mult)
    Y['size'] = BASE * mult
    if skip is not None: Y = Y[~skip]
    Y = Y[cap_keep(Y.ts.to_numpy(float), Y.secs.to_numpy(float))].copy()
    Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006; Y['rug'] = Y.ret < -0.4
    return Y

def trap_flags(pit_rows):
    """mint-level flags from per-buyer point-in-time rows."""
    P = pit_rows; f = {}
    for n, r in GRID:
        f[f'T{n}_{int(-r*100)}'] = P[(P.n_past >= n) & (P.m_ret <= r)].mint.unique()
    for n, s in LGRID:
        f[f'L{n}_{int(s*100)}'] = P[(P.n_past >= n) & (P.lose_sh >= s)].mint.unique()
    fs = (P.same_n24 >= 5) & (P.early_sol >= 0.01)
    f['FS'] = P[fs].mint.unique()
    f['FSL'] = P[fs & (P.n_past >= 5) & (P.m_ret <= -0.3)].mint.unique()
    nf = f'{C}/nightly_flags.parquet'
    if os.path.exists(nf):
        N = pd.read_parquet(nf)
        for c in ('N_T10_40', 'N_L10_60'): f[c] = N[N[c]].mint.unique()
    return f
