"""paper1 report: compact code-block tables (Discord). usage: SUF=s1 python report.py -> report_<SUF>.txt"""
import os, json
import numpy as np, pandas as pd
P = '/root/aiden-bot/research/paper1'
SUF = os.environ.get('SUF', 's1')
R = pd.read_csv(f'{P}/runs_{SUF}.csv'); D = pd.read_csv(f'{P}/daily_{SUF}.csv')
Pk = pd.read_parquet(f'{P}/picks_{SUF}.parquet')
seeds = sorted(R.seed.unique()); ns = len(seeds)
T25 = 1795564800  # 2026-11-25 00:00 UTC
out = []
def p(s=''): out.append(s)

def g(m, pause, per, col):
    x = R[(R.model == m) & (R.pause == pause) & (R.per == per)]
    return x.set_index('seed')[col]

def maxdd(x):
    c = np.concatenate([[0.0], np.cumsum(x)]); return float((c - np.maximum.accumulate(c)).min())

rank = {}
for pause in (0, 1):
    rows = []
    for m in R.model.unique():
        if not len(g(m, pause, 'TT', 'dd')):
            continue
        tt_dd = g(m, pause, 'TT', 'dd'); ttn = g(m, pause, 'TTN', 'dd')
        tune = g(m, pause, 'TUNE', 'sol'); test = g(m, pause, 'TEST', 'sol')
        passn = int(((tune > 0) & (test > 0)).sum())
        wd = D[(D.model == m) & (D.pause == pause) & D.per.isin(['TUNE', 'TEST', 'NEW'])]
        rows.append(dict(model=m, tune=g(m, pause, 'TUNE', 'sol_day').mean(), test=g(m, pause, 'TEST', 'sol_day').mean(),
                         new=g(m, pause, 'NEW', 'sol_day').mean(), d2=g(m, pause, 'D2', 'sol').mean(),
                         d3=g(m, pause, 'D3', 'sol').mean() if len(g(m, pause, 'D3', 'sol')) else np.nan,
                         ttdd_mean=tt_dd.mean(), ttdd_worst=tt_dd.min(), ttn_dd_worst=ttn.min(),
                         buys=g(m, pause, 'ALL', 'buys_day').mean(), rug=g(m, pause, 'ALL', 'rug').mean() * 100,
                         ppd=(g(m, pause, 'TTN', 'sol') / -ttn).mean(), worst_day=wd.groupby('seed').sol.min().min(),
                         ttn_sol_day=g(m, pause, 'TTN', 'sol_day').mean(), passn=passn,
                         wallet=4 * -ttn.min()))
    T = pd.DataFrame(rows)
    T['tt_sol_day'] = [g(m, pause, 'TT', 'sol_day').mean() for m in T.model]
    T = T.sort_values(['ttdd_worst', 'tt_sol_day'], ascending=[False, False]).reset_index(drop=True)
    rank[pause] = T
    p(f'{"MAIN: NO weather pause (= live)" if pause == 0 else "REFERENCE: WITH weather pause (theta 0.054)"} - '
      f'{ns} seed{"s" if ns > 1 else ""} ({",".join(map(str, seeds))}), flat 0.05 SOL, max 5 open. SOL/day = mean of seeds.')
    p('```')
    p(f'{"#":<2}{"model":<9}{"TUNE":>7}{"TEST":>7}{"NEW":>7}{"2Dec":>7}{"3Dec*":>7}{"DD T+T":>8}{"worst":>7}'
      f'{"buy/d":>6}{"rug%":>6}{"P/|DD|":>7}{"wDay":>7}{"pass":>5}{"wallet":>7}')
    for i, r in T.iterrows():
        p(f'{i+1:<2}{r.model:<9}{r.tune:>+7.3f}{r.test:>+7.3f}{r.new:>+7.3f}{r.d2:>+7.3f}{r.d3:>+7.3f}{r.ttdd_mean:>8.3f}'
          f'{r.ttdd_worst:>7.3f}{r.buys:>6.0f}{r.rug:>6.1f}{r.ppd:>7.2f}{r.worst_day:>7.3f}{f"{r.passn}/{ns}":>5}{r.wallet:>7.2f}')
    p('```')
p('TUNE/TEST/NEW = SOL/day; 2Dec/3Dec = SOL that day (3Dec* = so far today, paper-bot inputs). DD T+T = max drawdown over')
p('TUNE+TEST (mean of seeds), worst = worst seed. P/|DD| = profit / |max DD| over TUNE+TEST+NEW. wDay = worst day (worst seed,')
p('TUNE..NEW). pass = seeds profitable in BOTH TUNE and TEST. wallet = 4 x worst-seed max DD over TUNE+TEST+NEW (SOL).')
p('Ranked by worst-seed DD over TUNE+TEST, then profit.')
p()
# per-period DD (main)
p('Max DD per period, NO pause (mean / worst seed):')
p('```')
p(f'{"model":<9}' + ''.join(f'{x:>13}' for x in ['TUNE', 'TEST', 'NEW', '2Dec']))
for m in rank[0].model:
    p(f'{m:<9}' + ''.join(f'{g(m, 0, x, "dd").mean():>7.3f}/{g(m, 0, x, "dd").min():>5.2f}' for x in ['TUNE', 'TEST', 'NEW', 'D2']))
p('```')
# paper reference
p('Paper bot (REFERENCE ONLY, not evidence) since 25 Nov 00:00 UTC, scaled to 0.05 SOL with the same cost formula, paper has')
p('the pause and NO max-5 cap; backtest = seed 1, with pause + cap, same window:')
p('```')
p(f'{"model":<9}{"paper buys":>11}{"SOL":>8}{"DD":>7}{"rug%":>6} |{"bt buys":>8}{"SOL":>8}{"DD":>7}{"rug%":>6}')
Tr = pd.read_json('/root/aiden-bot/data/trades.jsonl', lines=True, precise_float=True)
Tr = Tr[Tr.ts >= T25].sort_values('ts')
for m in rank[0].model:
    a = Tr[Tr.model == m]; pa = 0.05 * (a.ret + 0.006) - 0.0006
    b = Pk[(Pk.model == m) & (Pk.seed == seeds[0]) & (Pk.pause == 1) & (Pk.ts >= T25)].sort_values('ts')
    p(f'{m:<9}{len(a):>11}{pa.sum():>+8.2f}{maxdd(pa.to_numpy()):>7.2f}{(a.ret < -0.4).mean()*100:>6.1f} |'
      f'{len(b):>8}{b.pnl.sum():>+8.2f}{maxdd(b.pnl.to_numpy()):>7.2f}{(b.ret < -0.4).mean()*100:>6.1f}')
p('```')
p(f'paper trades up to {pd.to_datetime(Tr.ts.max(), unit="s")} UTC')
txt = '\n'.join(out)
open(f'{P}/report_{SUF}.txt', 'w').write(txt)
rank[0].to_csv(f'{P}/rank_{SUF}.csv', index=False); rank[1].to_csv(f'{P}/rank_pause_{SUF}.csv', index=False)
print(txt)
