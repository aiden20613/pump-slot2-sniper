"""fplink report: SUF=final PAUSE=1 python report.py -> report_<SUF>.txt"""
import os, json, glob
import numpy as np, pandas as pd
P = '/root/aiden-bot/research/fplink'
SUF = os.environ.get('SUF', 'final'); PAUSE = int(os.environ.get('PAUSE', '1'))
R = pd.read_csv(f'{P}/runs_{SUF}.csv'); R = R[R.pause == PAUSE]
out = []
def p(s=''): out.append(s)
vars_ = [v for v in ['FP', 'FPL', 'FPLL'] if v in set(R.model)]
seeds = sorted(set(R.seed))
pers = [x for x in ['TUNE', 'TEST', 'NEW', 'DEC2_6', 'S1'] if x in set(R.per)]
p(f'fplink {SUF}: pause={"ON (crash pause, = live fp rule)" if PAUSE else "OFF"}; seeds {seeds}; flat 0.05 SOL, max 5 open')
p('SOL/day (mean of seeds) | max DD mean / worst seed')
p(f'{"var":6}' + ''.join(f'{x:>22}' for x in pers))
for v in vars_:
    row = f'{v:6}'
    for q in pers:
        g = R[(R.model == v) & (R.per == q)]
        row += f'  {g.sol_day.mean():+.3f} {g.dd.mean():+.2f}/{g.dd.min():+.2f}' if len(g) else f'{"":>22}'
    p(row)
p('buys/day | rug% (ret<-40%) | factory-family% (to 3 Dec)')
for v in vars_:
    row = f'{v:6}'
    for q in pers:
        g = R[(R.model == v) & (R.per == q)]
        row += f'  {g.buys_day.mean():5.0f} {g.rug.mean():4.1f} {g.fac.mean():5.1f}    ' if len(g) else f'{"":>22}'
    p(row)
if 'TUNE' in pers and 'TEST' in pers:
    p('PASS RULE vs FP (per seed: smaller DD in BOTH TUNE and TEST; >= 3/4 seeds; TUNE+TEST profit >= 90% of FP)')
    for v in vars_[1:]:
        n = 0; det = []
        for k in seeds:
            def g(m, q): return R[(R.model == m) & (R.per == q) & (R.seed == k)]
            ok = all(g(v, q).dd.iloc[0] > g('FP', q).dd.iloc[0] for q in ('TUNE', 'TEST'))
            n += ok; det.append(f's{k}:{"Y" if ok else "n"}')
        pr = lambda m: R[(R.model == m) & R.per.isin(['TUNE', 'TEST'])].sol.sum()
        pct = 100 * pr(v) / pr('FP')
        p(f'  {v}: DD better on {n}/{len(seeds)} seeds ({" ".join(det)}), profit {pct:.0f}% of FP -> '
          f'{"PASS" if n >= 3 and pct >= 90 else "FAIL"}')
txt = '\n'.join(out); open(f'{P}/report_{SUF}{"" if PAUSE else "_nopause"}.txt', 'w').write(txt + '\n'); print(txt)
