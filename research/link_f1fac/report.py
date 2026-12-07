"""link_f1fac report from runs_<SUF>.csv / daily_<SUF>.csv / acc_<SUF>.csv.  usage: report.py SUF [SEEDS]"""
import sys
import numpy as np, pandas as pd
P = '/root/aiden-bot/research/link_f1fac'; SUF = sys.argv[1]
R = pd.read_csv(f'{P}/runs_{SUF}.csv'); D = pd.read_csv(f'{P}/daily_{SUF}.csv')
seeds = sorted(R.seed.unique())
R = R[R.groupby('var').seed.transform('nunique') == len(seeds)]
PERS = ['TUNE', 'TEST', 'NEW', 'D2_6']
def row(v):
    s = f'{v:14s}'
    for p in PERS:
        g = R[(R['var'] == v) & (R.per == p)]
        s += f'  {g.sol_day.mean():+.3f} {g.dd.mean():+.2f}/{g.dd.min():+.2f}' if len(g) else ' ' * 22
    return s
def passrule(v, base):
    a = R[R['var'] == v].set_index(['seed', 'per']); b = R[R['var'] == base].set_index(['seed', 'per'])
    n = sum(all(a.loc[(k, p), 'dd'] > b.loc[(k, p), 'dd'] for p in ('TUNE', 'TEST')) for k in seeds)
    prof = a.xs('TT', level='per').sol.sum() / b.xs('TT', level='per').sol.sum() * 100
    need = (len(seeds) * 3 + 3) // 4
    return n, prof, ('PASS' if n >= need and prof >= 90 else 'FAIL')
out = [f'link_f1fac report {SUF}: {len(seeds)} seed(s) {seeds}. SOL/day mean | max DD mean/worst seed. SIMULATED walk-forward.',
       f'{"variant":14s}  {"TUNE":22s}{"TEST":22s}{"NEW":22s}{"2-6 Dec*":22s} pass  profit']
def block(vs, base, extra=None):
    for v in vs:
        if v not in set(R['var']): continue
        t = row(v)
        if v != base and base in set(R['var']):
            n, pr, ok = passrule(v, base); t += f'  {n}/{len(seeds)} {pr:4.0f}% {ok} vs {base}'
            if extra and extra.get(v) in set(R['var']):
                n2, pr2, ok2 = passrule(v, extra[v]); t += f' | {n2}/{len(seeds)} {pr2:4.0f}% {ok2} vs {extra[v]}'
        out.append(t)
out.append('== F1 + link inputs (baseline F1)'); block(['F1', 'F1L', 'F1LL'], 'F1')
for m in ('F1', 'V1F'):
    out.append(f'== {m} + factory veto (baseline {m} no veto; second = vs OLD detector at the same line)')
    vs = [m] + [f'{m}|{d}{t}' for t in (0.2, 0.3) for d in ('OLD', 'LK', 'LX', 'LT')]
    block(vs, m, {f'{m}|{d}{t}': f'{m}|OLD{t}' for t in (0.2, 0.3) for d in ('LK', 'LX', 'LT')})
out.append('\nmax DD per seed (TUNE / TEST)')
vlist = [v for v in ['F1', 'F1L', 'F1LL', 'F1|OLD0.2', 'F1|LK0.2', 'F1|LX0.2', 'V1F', 'V1F|OLD0.2', 'V1F|LK0.2', 'V1F|LX0.2',
                     'F1|OLD0.3', 'F1|LK0.3', 'F1|LX0.3', 'V1F|OLD0.3', 'V1F|LK0.3', 'V1F|LX0.3'] if v in set(R['var'])]
for v in vlist:
    a = R[R['var'] == v].set_index(['seed', 'per']).dd
    out.append(f'{v:14s} ' + '  '.join(f's{k} {a[(k, "TUNE")]:+.2f} {a[(k, "TEST")]:+.2f}' for k in seeds))
out.append('\nbuys/day | rugs % (ret < -40%)')
for v in vlist:
    g = R[R['var'] == v]
    out.append(f'{v:14s} ' + '  '.join(f'{p} {g[g.per == p].buys_day.mean():4.0f} {g[g.per == p].rug.mean():4.1f}' for p in PERS))
out.append('\nSOL per day 2-6 Dec (mean of seeds)')
dd_ = D[D.per == 'D2_6'].groupby(['var', 'day']).sol.mean().unstack()
for v in vlist:
    if v in dd_.index: out.append(f'{v:14s} ' + ' '.join(f'{x:+.2f}' for x in dd_.loc[v]) + f'  total {dd_.loc[v].sum():+.2f}')
try:
    A = pd.read_csv(f'{P}/acc_{SUF}.csv')
    out.append('\nDETECTOR ACCURACY (mean of seeds). all launches: AUC, catch% / precision% at P>=0.2 and 0.3.  F1 picks: AUC(rug),'
               ' rugs caught % / good coins (hit +30%) blocked % / picks blocked % at 0.2 | 0.3')
    for p in PERS + ['ALL']:
        out.append(f'-- {p}')
        for d in ('OLD', 'LK', 'LX', 'LT'):
            g = A[(A.det == d) & (A.per == p)]
            if not len(g) or g.seed.nunique() < len(seeds): continue
            m = g.mean(numeric_only=True)
            out.append(f'  {d:4s} AUC {m.auc:.3f}  0.2: {100*m["rec0.2"]:4.1f}/{100*m["prec0.2"]:4.1f}  0.3: {100*m["rec0.3"]:4.1f}/{100*m["prec0.3"]:4.1f}'
                       f'  | picks AUC(rug) {m.pick_rug_auc:.3f}  0.2: {100*m["rugcaught0.2"]:4.1f}/{100*m["goodblk0.2"]:4.1f}/{100*m["blk0.2"]:4.1f}'
                       f'  0.3: {100*m["rugcaught0.3"]:4.1f}/{100*m["goodblk0.3"]:4.1f}/{100*m["blk0.3"]:4.1f}')
except FileNotFoundError:
    pass
out.append('*2-6 Dec = partly seen (earlier studies looked at these days).')
open(f'{P}/report_{SUF}.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
