"""Compact summary tables from grid.csv / grid_runs.csv / qgroup.csv -> summary_tables.txt"""
import pandas as pd, numpy as np
R = '/root/aiden-bot/research/nonsol-live'
G = pd.read_csv(f'{R}/grid.csv'); GR = pd.read_csv(f'{R}/grid_runs.csv'); Q = pd.read_csv(f'{R}/qgroup.csv')
OPT = ['A q98 (NS cut)', 'A q98 (SOL cut)', 'B q98', 'C q98', 'A q99 (NS cut)', 'A q99 (SOL cut)', 'B q99', 'C q99',
       'Ash q98 (NS cut)', 'Bsh q98', 'Csh q98', 'B q98 any-quote (not tradable)', 'blind NS established', 'SOL F1 q98', 'SOL F1 q99']
PERS = ['VAL', 'TEST', 'RECENT', 'ALL'] + [f'11-{d}' for d in range(17, 25)]
out = []
def p(s=''): out.append(s); print(s)
def fmt(r):
    return (f"{r.buys_day:7.1f} {r.pct_buy:+6.2f}% ({r.pct_min:+.2f}..{r.pct_max:+.2f}) {r.sol05_day:+7.3f} ({r.sol05_min:+.3f}..{r.sol05_max:+.3f}) "
            f"{r.sol10_day:+7.3f} {r.sol05_fix_day:+7.3f} {r.sol05_stress_day:+7.3f} {r.dd05:6.2f} ({r.dd05_min:6.2f}) {r.worst05:+6.3f} "
            f"{r.crash_share*100 if pd.notna(r.crash_share) else np.nan:5.1f}% {r.ce_share*100 if pd.notna(r.ce_share) else np.nan:4.1f}% "
            f"{r.ce_pnl_share*100 if pd.notna(r.ce_pnl_share) else np.nan:6.1f}%")
H = ('option                          buys/d  %/buy mean (seed min..max)  SOL/d@0.05 (min..max)    @0.1   @0.05 swap+0.0005/tr  0.5%/leg  maxDD@0.05 (worst seed) worstday crash  CE  CE-P&L')
for per in PERS:
    p(f'\n== {per}  (mean of seeds; DD/worst day at 0.05 SOL)'); p(H)
    for o in OPT:
        r = G[(G.option == o) & (G.period == per)]
        if len(r): p(f'{o:32s}{fmt(r.iloc[0])}  seeds={int(r.iloc[0].seeds)}')
p('\n== per-seed SOL/day at 0.05 and max DD (ALL 10-30..11-24)')
for o in OPT:
    x = GR[(GR.option == o) & (GR.period == 'ALL')].sort_values('seed')
    p(f'{o:32s}' + '  '.join(f's{int(s.seed)}: {s.sol05_day:+.3f} DD {s.dd05:.2f}' for s in x.itertuples()))
p('\n== per quote group (mean of seeds): buys/day, %/buy, SOL/day@0.05, DD, crash')
for o in ['A q98 (NS cut)', 'B q98', 'C q98', 'B q99', 'C q99']:
    for per in ['VAL', 'TEST', 'RECENT', 'ALL']:
        x = Q[(Q.option == o) & (Q.period == per)].sort_values('buys_day', ascending=False)
        p(f'{o} {per}: ' + ' | '.join(f'{r.qgroup} {r.buys_day:.1f}/d {r.pct_buy:+.2f}% {r.sol05_day:+.3f} DD {r.dd05:.2f} cr {r.crash_share*100:.1f}%' for r in x.itertuples()))
open(f'{R}/summary_tables.txt', 'w').write('\n'.join(out) + '\n')
