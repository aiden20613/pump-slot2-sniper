"""BUYSEQ stage 2/3 evaluation (SIMULATED walk-forward, live rule). env SEEDS=1  TAG=s1
 BASE        V1F slot-1 only (facgate ALL scores, line = q98 of yesterday's scores) = facgate/run3.py BASE exactly
 BS1         BUYSEQ model, slot 1 only (k=1 -> buy slot 2), line q98 of yesterday's k=1 scores  (model check, no waiting)
 BS<K>_q<Q>  BUYSEQ, scan k = 1..K, buy at the FIRST k with score >= line; line = value that 'Q-quantile' of yesterday's launches
             cross (per-launch max over k <= K, launches without rows count as never crossing) -> buys/day ~ (100-Q)% of launches
 BS25_pk     per-k line: line_k = yesterday's score at that k crossed by x% of launches, x chosen so total first-crossings = 2%
 MIX         BS25_q98 for factory-gated coins (M3 = det P >= 0.2 | bundle share >= 0.5 | trap early buyer), BASE for the rest
Live rule: tiers 0.5/1/1/1/2 x 0.0425 by margin over the line (edges 0.0065/0.0155/0.0292/0.0549), max 5 open (slot from
buy time t0 + 0.5 s + 0.4 s x (k-1) until exit), P&L = size*(ret+0.006)-0.0006, ret = label at that k (+30/-20/120 s from the buy).
-> runs_<TAG>.csv, legs_<TAG>.parquet, rank_<TAG>.csv, report_<TAG>.txt"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); import fg
sys.path.insert(0, '/root/aiden-bot/research/buyseq'); from bs import *
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]; TAG = os.environ.get('TAG', 's1')
G = fg.load_g(); ST = load_static(['mid', 'mint', 't0', 'day', 'g_m3']).set_index('mid')
NL = ST.groupby('day').size()                                  # launches per day (universe)
LABS = {}
def labels(d):
    if d not in LABS:
        R = pd.read_parquet(f'{S}/days/{d}.parquet', columns=['mid', 'k', 'ret', 'xsecs', 'pr2'])
        R['k'] = R.k.astype(np.int8); LABS[d] = R
    return LABS[d]

def line_q(L, n, q, kmax):
    mx = L[L.k <= kmax].groupby('mid').s.max().to_numpy()
    nsel = max(1, int(round((1 - q) * n)))
    srt = np.sort(mx)[::-1]
    return float(srt[nsel - 1]) if nsel <= len(srt) else float(srt[-1])

def line_pk(L, n, q, kmax):
    """per-k lines; common crossing share x per k, bisection so that first-crossing launches = (1-q) n"""
    Lk = L[L.k <= kmax]; byk = {k: np.sort(g.s.to_numpy())[::-1] for k, g in Lk.groupby('k')}
    target = (1 - q) * n
    def lines(x):
        nk = max(1, int(round(x * n)))
        return {k: (v[nk - 1] if nk <= len(v) else v[-1] - 1e-9) for k, v in byk.items()}
    def count(x):
        ln = lines(x); thr = Lk.k.map(ln).to_numpy()
        return Lk[Lk.s.to_numpy() >= thr].mid.nunique()
    lo, hi = 0.0, 1 - q
    for _ in range(30):
        mid = (lo + hi) / 2
        if count(mid) > target: hi = mid
        else: lo = mid
    return lines(lo)

def first_cross(Dr, line, kmax):
    X = Dr[Dr.k <= kmax]
    thr = X.k.map(line).to_numpy() if isinstance(line, dict) else np.full(len(X), line)
    X = X.assign(line=thr)[X.s.to_numpy() >= thr]
    return X.sort_values(['mid', 'k']).drop_duplicates('mid')

import re
def legs_bs(seed, var):
    out = []
    model, K, rule = re.match(r'^(BS|NSCS|NSAC|NSC|NS)(\d+)(?:_(q\d+|pk))?$', var).groups()
    for D in DAYS:
        f = f'{S}/scores/{model}_s{seed}_{D}.parquet'
        if not os.path.exists(f): return None
        A = pd.read_parquet(f); Dr = A[A.which == 'D']; L = A[A.which == 'L']
        last = DAYS_ALL[DAYS_ALL.index(D) - 1]; n = int(NL.get(last, 0))
        kmax = int(K)
        if rule == 'pk': line = line_pk(L, n, 0.98, kmax)
        else: line = line_q(L, n, int(rule[1:]) / 100 if rule else 0.98, kmax)
        P = first_cross(Dr, line, kmax)
        P = P.merge(labels(D), on=['mid', 'k'], how='left')
        P['tday'] = D; out.append(P)
    Y = pd.concat(out, ignore_index=True)
    st = ST.reindex(Y.mid.to_numpy())
    Y['mint'] = st.mint.to_numpy(); Y['t0'] = st.t0.to_numpy(np.float64); Y['g_m3'] = st.g_m3.to_numpy()
    Y = Y[Y.mint.isin(G.index)]
    Y['broad'] = Y.mint.map(G.broad); Y['fac'] = Y.mint.map(G.fac)
    Y['ts'] = Y.t0 + 0.4 * (Y.k - 1); Y['secs'] = Y.xsecs - 0.4 * (Y.k - 1)
    Y = Y[np.isfinite(Y.ret)].copy(); Y['m1'] = Y.s - Y.line; Y['cut'] = Y.line
    Y['tier'] = np.searchsorted(fg.LIVE, Y.m1.to_numpy(), 'left')
    return Y.sort_values('ts', kind='stable').reset_index(drop=True)

def legs_base(seed):
    S0 = fg.load_scores('ALL', seed); Y = fg.picks_rule(S0, G)
    Y['k'] = 1; Y['pr2'] = 1.0; Y['mid'] = Y.mint.map(pd.Series(ST.index, index=ST.mint)); Y['g_m3'] = Y.mid.map(ST.g_m3)
    return Y

def stats(Y, per, base):
    d = fg.stats(Y, per, base); K = Y[Y.per == per]
    d.update(med_buy_slot=float((K.k + 1).median()) if len(K) else np.nan, entry_vs_slot2=float(K.pr2.mean()) if len(K) else np.nan,
             entry_vs_slot2_late=float(K[K.k > 1].pr2.mean()) if (K.k > 1).any() else np.nan, late_share=100 * float((K.k > 1).mean()) if len(K) else np.nan,
             gated_share=100 * float(K.g_m3.mean()) if len(K) else np.nan)
    return d

VARS = os.environ.get('VARS', 'BS1,BS25_q98,BS25_q97,BS25_q99,BS25_pk,BS5_q98,BS10_q98,MIX').split(',')
COLS = ['mint', 'mid', 'tday', 'ts', 'k', 'ret', 'pr2', 'size', 'sol', 'rug', 'tp', 'broad', 'g_m3', 's', 'cut', 'tier']
rows, legs = [], []
for seed in SEEDS:
    B = legs_base(seed); base = fg.sim(B); V = {'BASE': base}; raw = {}
    for v in VARS:
        if v == 'MIX': continue
        Y = legs_bs(seed, v)
        if Y is None: print('missing scores', v, seed); continue
        raw[v] = Y; V[v] = fg.sim(Y)
    if 'MIX' in VARS and 'BS25_q98' in raw:  # noqa
        Y = raw['BS25_q98']; Bx = B[B.g_m3 != 1]; Yx = Y[Y.g_m3 == 1]
        M = pd.concat([Bx, Yx], ignore_index=True).sort_values('ts', kind='stable').reset_index(drop=True)
        V['MIX'] = fg.sim(M)
    for v, Y in V.items():
        legs.append(Y[COLS].assign(var=v, seed=seed))
        for per in fg.PER: rows.append(dict(var=v, seed=seed, per=per, **stats(Y, per, base)))
Gr = pd.DataFrame(rows); Gr.to_csv(f'{R}/runs_{TAG}.csv', index=False); Lg = pd.concat(legs); Lg.to_parquet(f'{R}/legs_{TAG}.parquet')
W = Gr.pivot_table(index=['var', 'seed'], columns='per', values=['sol_day', 'dd', 'sol'])
b = W.xs('BASE', level='var'); out = []
for v in Gr['var'].unique():
    w = W.xs(v, level='var'); bb = b.loc[w.index]
    better = ((w['dd']['TUNE'] > bb['dd']['TUNE'] + 1e-9) & (w['dd']['TEST'] > bb['dd']['TEST'] + 1e-9) &
              (w['sol']['TUNE'] + w['sol']['TEST'] >= 0.9 * (bb['sol']['TUNE'] + bb['sol']['TEST'])))
    out.append(dict(var=v, ddTT_worst=min(w['dd']['TUNE'].min(), w['dd']['TEST'].min()),
                    prof_TT=100 * (w['sol']['TUNE'] + w['sol']['TEST']).sum() / (bb['sol']['TUNE'] + bb['sol']['TEST']).sum(),
                    pass_seeds=int(better.sum()), n_seeds=len(w),
                    **{f'{p}_{k}': (w['sol_day'][p].mean() if k == 'day' else w['dd'][p].mean() if k == 'dd' else w['dd'][p].min())
                       for p in fg.PER for k in ('day', 'dd', 'ddw')}))
O = pd.DataFrame(out).sort_values(['pass_seeds', 'ddTT_worst', 'prof_TT'], ascending=[False, False, False]); O.round(3).to_csv(f'{R}/rank_{TAG}.csv', index=False)
M = Gr.groupby(['var', 'per'])[['sol_day', 'dd', 'buys_day', 'rug', 'tp', 'med_buy_slot', 'late_share', 'entry_vs_slot2', 'entry_vs_slot2_late', 'gated_share', 'new_buys', 'new_sol', 'gone_buys', 'gone_sol']].mean()
pd.set_option('display.width', 280); pd.set_option('display.max_rows', 500); pd.set_option('display.max_columns', 50)
with open(f'{R}/report_{TAG}.txt', 'w') as f:
    f.write(f'seeds {SEEDS}\nRANK (pass seeds, TUNE+TEST worst-seed DD, profit; pass = better DD TUNE and TEST at >= 90% TUNE+TEST profit)\n')
    f.write(O.round(3).to_string(index=False) + '\n\nPER PERIOD (mean of seeds)\n' + M.round(3).to_string() + '\n')
print(open(f'{R}/report_{TAG}.txt').read())
