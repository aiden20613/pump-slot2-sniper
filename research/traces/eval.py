"""Evaluate F1 vs trace variants with the LIVE rule: top 2% (yesterday's q98), tiers 0.0425 x [0.5,1,1,1,2] by margin s - cut
(live edges for F1; edges refit on TUNE margins (pooled 4 seeds, q20/40/60/80) for A-family), exits +30/-20/120 s (stored ret),
max 5 open, P&L per buy s*(ret+0.006) - 0.0006. Periods: TUNE 30 Oct-16 Nov, TEST 17-25 Nov, NEW 26-27 Nov.
Rug classifier (rc.py) active from 2 Nov: VETO t = skip if P(rug) >= t; NODBL t = no double size if P(rug) >= t.
TUNE choice rule (written before looking at TEST): among options with TUNE mean DD better than F1's and TUNE SOL/day >= 90% of
F1's, take the highest TUNE SOL/day / |DD|; per family (A / B / C) and overall.
Outputs research/traces/: runs.csv, table.txt, daily.csv, picks_s1.parquet, curves.parquet, stability.txt
"""
import heapq, os, glob, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/traces')
from wf import S, GROUPS
O = '/root/aiden-bot/research/traces' + os.environ.get('OSUB', ''); RW = '/root/aiden-bot/research/rugwave/scores'
MULT = np.array([0.5, 1, 1, 1, 2]); LIVE = np.array([0.0065, 0.0155, 0.0292, 0.0549])
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-11-27')}
DAYS = pd.date_range('2026-10-30', '2026-11-27').strftime('%Y-%m-%d').tolist()
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1,2,3,4').split(',')]
THR = (0.2, 0.3, 0.4, 0.5)
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'ret', 'secs', 'name']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
               if f[-18:-8] >= '2026-10-30'], ignore_index=True).drop_duplicates('mint', keep='first').set_index('mint')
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
def scores(var, seed):
    fl = []
    for d in DAYS:
        f = f'{RW}/F1_s{seed}_{d}.parquet' if (var == 'F1' and d <= '2026-11-25') else f'{S}/scores/{var}_s{seed}_{d}.parquet'
        if not os.path.exists(f): return None
        fl.append(pd.read_parquet(f))
    P = pd.concat(fl, ignore_index=True); P = P[P.s >= P.cut].copy(); J = L.reindex(P.mint)
    P['ts'] = J.ts.to_numpy(float); P['ret'] = J.ret.to_numpy(); P['secs'] = J.secs.fillna(120).to_numpy()
    return P[np.isfinite(P.ret)].sort_values('ts').reset_index(drop=True)
def rcp(src, seed, vn='rcT'):
    f = f'{S}/rc/{src}_{vn}_s{seed}.parquet'
    return pd.read_parquet(f).set_index('mint').p if os.path.exists(f) else None
VARS = ['F1', 'A'] + [f'A-{g}' for g in GROUPS] + [f'F1+{g}' for g in GROUPS]
picks = {}
for v in VARS:
    Ps = {s: scores(v, s) for s in SEEDS}
    if all(p is not None for p in Ps.values()): picks[v] = Ps
print('variants with all seeds:', list(picks))
EDGE = {}
for v, Ps in picks.items():
    tp = pd.concat(Ps.values()); tp = tp[(tp.day >= PER['TUNE'][0]) & (tp.day <= PER['TUNE'][1])]
    EDGE[v] = np.quantile((tp.s - tp.cut).to_numpy(), [.2, .4, .6, .8])
import json; json.dump({k: list(map(float, v)) for k, v in EDGE.items()}, open(f'{O}/edges.json' if len(SEEDS) == 4 else f'{O}/edges_{len(SEEDS)}seeds.json', 'w'))
# options: name -> (family, var, edges, rc src or None, rc variant, mode, thr)
OPT = {'F1 (live)': ('base', 'F1', 'live', None, None, None, None)}
for v in picks:
    if v == 'F1': continue
    OPT[f'{v} own edges'] = ('A' if v == 'A' else ('ablation' if v.startswith('A-') else 'single group'), v, 'own', None, None, None, None)
if 'A' in picks: OPT['A live edges'] = ('A', 'A', 'live', None, None, None, None)
for src, fam, ed in (('F1', 'B', 'live'), ('A', 'C', 'own')):
    if src not in picks: continue
    for vn in ('rcT', 'rc0'):
        if any(rcp(src, s, vn) is None for s in SEEDS): continue
        for mode in ('VETO', 'NODBL'):
            for t in THR:
                nm = f"{'F1' if src == 'F1' else 'A'} + {'rug' if vn == 'rcT' else 'rug(no traces)'} {mode} {t}"
                OPT[nm] = (fam if vn == 'rcT' else fam + '0', src, ed, src, vn, mode, t)
rows, daily, curves, keep1 = [], [], {}, []
for on, (fam, v, ed, src, vn, mode, t) in OPT.items():
    for s in SEEDS:
        Y = picks[v][s].copy()
        E = LIVE if ed == 'live' else EDGE[v]
        mult = MULT[np.searchsorted(E, (Y.s - Y.cut).to_numpy(), 'left')]
        keep = np.ones(len(Y), bool)
        if src is not None:
            p = rcp(src, s, vn).reindex(Y.mint).to_numpy()
            hi = np.nan_to_num(p, nan=0.0) >= t
            if mode == 'VETO': keep = ~hi
            else: mult = np.where(hi, np.minimum(mult, 1), mult)
        Y['size'] = 0.0425 * mult; Y = Y[keep]
        Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006
        Y = Y[cap_keep(Y.ts.to_numpy(), Y.secs.to_numpy())]
        dser = Y.groupby('day').sol.sum().reindex(DAYS).fillna(0)
        daily.append(dser.rename((on, s)))
        curves[(on, s)] = Y[['ts', 'sol']]
        if s == 1: keep1.append(Y[['mint', 'day', 'ts', 's', 'cut', 'ret', 'size', 'sol']].assign(option=on))
        for per, (a, b) in PER.items():
            K = Y[(Y.day >= a) & (Y.day <= b)]; nd = sum(a <= d <= b for d in DAYS)
            rows.append(dict(option=on, family=fam, seed=s, per=per, sol=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()), n=len(K) / nd,
                             rug=(K.ret < -.4).mean(), pb=K.ret.mean(), worst=dser.loc[a:b].min()))
    print('done', on, flush=True)
G = pd.DataFrame(rows); G.to_csv(f'{O}/runs.csv', index=False)
pd.concat(daily, axis=1).to_csv(f'{O}/daily.csv')
pd.concat(keep1).to_parquet(f'{O}/picks_s1.parquet')
A = G.groupby(['option', 'family', 'per']).agg(sol=('sol', 'mean'), dd=('dd', 'mean'), ddw=('dd', 'min'), n=('n', 'mean'), rug=('rug', 'mean'),
                                               pb=('pb', 'mean'), worst=('worst', 'mean')).reset_index()
W = A.pivot_table(index=['option', 'family'], columns='per', values=['sol', 'dd', 'ddw', 'n', 'rug', 'pb', 'worst'])
W.columns = [f'{p}_{c}' for c, p in W.columns]; W = W.reset_index()
base = G[G.option == 'F1 (live)'].set_index(['seed', 'per']).dd
for per in ('TEST', 'TUNE', 'NEW'):
    W[f'{per}_better'] = [sum(G[(G.option == o) & (G.seed == s) & (G.per == per)].dd.iloc[0] > base[(s, per)] for s in SEEDS) for o in W.option]
W['TUNE_eff'] = W.TUNE_sol / W.TUNE_dd.abs(); W['TEST_eff'] = W.TEST_sol / W.TEST_dd.abs()
b = W[W.option == 'F1 (live)'].iloc[0]
elig = W[(W.option != 'F1 (live)') & (W.TUNE_dd > b.TUNE_dd) & (W.TUNE_sol >= 0.9 * b.TUNE_sol)]
chosen = {}
for fam in ('A', 'B', 'C'):
    e = elig[elig.family == fam]
    if len(e): chosen[fam] = e.sort_values('TUNE_eff', ascending=False).option.iloc[0]
e = elig[elig.family.isin(['A', 'B', 'C'])]
chosen['overall'] = e.sort_values('TUNE_eff', ascending=False).option.iloc[0] if len(e) else 'F1 (live)'
W = W.sort_values(['TEST_dd', 'TEST_sol'], ascending=[False, False])
W.to_csv(f'{O}/summary.csv', index=False)
hdr = (f"{'option':34s} {'fam':6s} TEST/d  DD    wDD   wDay buys rug%  /buy | TUNE/d  DD   | NEW/d  DD   | better T/U/N | eff T/U")
out = [f'SIMULATED walk-forward, {len(SEEDS)} seeds (mean / worst seed), live rule, max 5 open. TEST 17-25 Nov, TUNE 30 Oct-16 Nov, NEW 26-27 Nov.',
       f'TUNE-chosen: ' + ', '.join(f'{k}={v}' for k, v in chosen.items()), hdr]
for r in W.itertuples():
    mk = ' *' if r.option in chosen.values() else ''
    out.append(f"{r.option[:34]:34s} {r.family[:6]:6s} {r.TEST_sol:+.3f} {r.TEST_dd:+.3f} {r.TEST_ddw:+.3f} {r.TEST_worst:+.2f} {r.TEST_n:4.0f} {r.TEST_rug*100:4.1f} {r.TEST_pb*100:+5.1f}% | "
               f"{r.TUNE_sol:+.3f} {r.TUNE_dd:+.3f} | {r.NEW_sol:+.3f} {r.NEW_dd:+.3f} | {r.TEST_better}/{r.TUNE_better}/{r.NEW_better} | {r.TEST_eff:.2f}/{r.TUNE_eff:.2f}{mk}")
open(f'{O}/table.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
# mean-over-seeds cumulative curves (hourly) for the chart
hrs = np.arange(int(min(c.ts.min() for c in curves.values()) // 3600) * 3600, int(max(c.ts.max() for c in curves.values()) // 3600 + 2) * 3600, 3600)
C = {}
for on in OPT:
    ser = [curves[(on, s)].groupby((curves[(on, s)].ts // 3600) * 3600).sol.sum().reindex(hrs).fillna(0).cumsum().values for s in SEEDS]
    C[on] = np.mean(ser, axis=0)
pd.DataFrame(C, index=hrs).to_parquet(f'{O}/curves.parquet')
pd.Series(chosen).to_json(f'{O}/chosen.json')
