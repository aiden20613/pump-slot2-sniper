"""Evaluate tighter cutoffs (q98 / q99 / q99.5 / q99.8 / q99.9) for variants B and C from scores_tight/.
Same P&L formulas as eval.py (0.05 SOL a buy, established quotes only). -> tight_grid.csv, tight_picks.parquet, stdout table."""
import glob, re, sys
import numpy as np, pandas as pd
R = '/root/aiden-bot/research/nonsol-live'
sys.argv = ['eval']
src = open(f'{R}/eval.py').read().split('rows, qrows, picks = [], [], []')[0]   # PER, sol05, stress, T, stats
src = src.replace("for f in sorted(glob.glob(f'{R}/scores/*.parquet')):", "for f in sorted(glob.glob(f'{R}/scores_tight/*.parquet')):")
exec(src)
CUTS = [('q98', 'cut98'), ('q99', 'cut99'), ('q99.5', 'cut995'), ('q99.8', 'cut998'), ('q99.9', 'cut999')]
rows, picks = [], []
for (v, seed), fl in sorted(runs.items()):
    if len(fl) < len(ALLDAYS): print('incomplete', v, seed, len(fl)); continue
    S = pd.concat([pd.read_parquet(f) for f in fl], ignore_index=True).join(T.drop(columns='day'), on='mint')
    ns = S[(S.set == 'NS') & S.established]
    for name, c in CUTS:
        P = ns[ns.s >= ns[c]]; o = f'{v} {name}'
        picks.append(P[['mint', 'ts', 'day', 'ret', 'qgroup', 'curve_end', 'why', 's']].assign(option=o, seed=seed))
        for per, (a, b) in PER.items():
            pdays = [d for d in ALLDAYS if a <= d <= b]
            rows.append(dict(option=o, seed=seed, period=per, **stats(P[(P.day >= a) & (P.day <= b)], pdays)))
G = pd.DataFrame(rows); G.to_csv(f'{R}/tight_grid_runs.csv', index=False)
pd.concat(picks, ignore_index=True).to_parquet(f'{R}/tight_picks.parquet')
M = G.groupby(['option', 'period']).agg(seeds=('seed', 'nunique'), buys_day=('buys_day', 'mean'), pct=('pct_buy', 'mean'),
                                         pct_min=('pct_buy', 'min'), pct_max=('pct_buy', 'max'), sol05=('sol05_day', 'mean'),
                                         sol05_min=('sol05_day', 'min'), sol05_max=('sol05_day', 'max'), fix=('sol05_fix_day', 'mean'),
                                         dd=('dd05', 'mean'), dd_worst=('dd05', 'min'), worst=('worst05', 'mean'),
                                         crash=('crash_share', 'mean'), pos_days=('pos_days', 'mean')).reset_index()
M.to_csv(f'{R}/tight_grid.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
for per in ['ALL', 'VAL', 'TEST', 'RECENT']:
    print(f'\n== {per}'); print(M[M.period == per].drop(columns='period').round(4).to_string(index=False))
print('\n== daily SOL at 0.05 (mean of seeds)')
D = G[G.period.str.match(r'\d\d-\d\d')].groupby(['option', 'period']).sol05_day.mean().unstack().round(3)
print(D.to_string())
# parity: q98/q99 cut values must equal the original run's
o = pd.concat([pd.read_parquet(f, columns=['day', 'cut98', 'cut99']).head(1).assign(f=f.split('/')[-1]) for f in glob.glob(f'{R}/scores/[BC]_s*_*.parquet')])
n = pd.concat([pd.read_parquet(f, columns=['day', 'cut98', 'cut99']).head(1).assign(f=f.split('/')[-1]) for f in glob.glob(f'{R}/scores_tight/[BC]_s*_*.parquet')])
j = o.merge(n, on='f', suffixes=('_o', '_n'))
print('\nparity with the first run:', len(j), 'files, max |cut98 diff|', float((j.cut98_o - j.cut98_n).abs().max()),
      'max |cut99 diff|', float((j.cut99_o - j.cut99_n).abs().max()))
