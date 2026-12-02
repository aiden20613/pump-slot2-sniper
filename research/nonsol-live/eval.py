"""Evaluate the non-SOL walk-forward scores (scores/<V>_s<seed>_<D>.parquet) -> grid_runs.csv (per seed), grid.csv
(mean of seeds + min/max), qgroup.csv, picks.parquet (every pick, every option/seed), summary tables on stdout.

P&L per buy:
  0.05 SOL (live size): sol05 = 0.05 * (ret + 0.006) - 0.0006 - 0.00006   (skill formula + live extra fixed cost)
  0.1 SOL (engine scale): sol10 = 0.1 * ret                                (ret already holds 0.0006 fixed)
Swap-cost scenarios (non-SOL only; at 0.05): 0 (swap inside the buy/sell tx), fix = -0.0005 SOL per trade (two separate
swap txs), stress = 0.5% per leg: -0.005 * 0.05 * (2 + ret + 0.006).
"""
import glob, os, re, sys
import numpy as np, pandas as pd
R = '/root/aiden-bot/research/nonsol-live'
PER = {'VAL': ('2026-10-30', '2026-11-08'), 'TEST': ('2026-11-09', '2026-11-16'), 'RECENT': ('2026-11-17', '2026-11-24'),
       'ALL': ('2026-10-30', '2026-11-24')}
for d in pd.date_range('2026-11-17', '2026-11-24').strftime('%Y-%m-%d'):
    PER[d[5:]] = (d, d)
def sol05(r): return 0.05 * (r + 0.006) - 0.0006 - 0.00006
def stress(r): return sol05(r) - 0.005 * 0.05 * (2 + r + 0.006)

T = pd.read_parquet(f'{R}/table.parquet', columns=['mint', 'ts', 'day', 'ret', 'why', 'secs', 'crash', 'curve_end', 'qgroup',
                                                   'established', 'nonsol', 'recreated', 'name'])
T = T[~T.recreated].drop(columns='recreated').set_index('mint')
runs = {}
for f in sorted(glob.glob(f'{R}/scores/*.parquet')):
    v, s, d = re.match(r'.*/(\w+?)_s(\d+)_(\d{4}-\d\d-\d\d)\.parquet', f).groups()
    runs.setdefault((v, int(s)), []).append(f)
ALLDAYS = sorted(pd.date_range(*PER['ALL']).strftime('%Y-%m-%d'))

def options(v, S):
    ns = S[S.set == 'NS']; est = ns.established
    o = {}
    if v in ('A', 'Ash'):
        o[f'{v} q98 (NS cut)'] = ns[est & (ns.s >= ns.cut98)]
        o[f'{v} q99 (NS cut)'] = ns[est & (ns.s >= ns.cut99)]
        o[f'{v} q98 (SOL cut)'] = ns[est & (ns.s >= ns.cut_sol98)]
        o[f'{v} q99 (SOL cut)'] = ns[est & (ns.s >= ns.cut_sol99)]
        sol = S[S.set == 'SOL']
        if v == 'A':
            o['SOL F1 q98'] = sol[sol.s >= sol.cut_sol98]
            o['SOL F1 q99'] = sol[sol.s >= sol.cut_sol99]
    else:
        o[f'{v} q98'] = ns[est & (ns.s >= ns.cut98)]
        o[f'{v} q99'] = ns[est & (ns.s >= ns.cut99)]
        if v in ('B', 'C'):
            o[f'{v} q98 any-quote (not tradable)'] = ns[ns.s >= ns.cut98]
    # blind: every established non-SOL launch (once per day set; reported under variant B only)
    if v == 'B':
        o['blind NS established'] = ns[est]
    return o

def stats(x, pdays):
    x = x.sort_values('ts'); r = x.ret.to_numpy(); s = sol05(r); y = np.cumsum(s)
    dd = float(min(0.0, (y - np.maximum.accumulate(np.r_[0, y])[1:]).min())) if len(y) else 0.0
    day = pd.Series(s, index=x.day.values).groupby(level=0).sum().reindex(pdays).fillna(0)
    nd = len(pdays); ce = x.curve_end.to_numpy(bool)
    return dict(buys=len(x), buys_day=len(x) / nd, pct_buy=r.mean() * 100 if len(x) else np.nan, sol05_day=s.sum() / nd,
                sol10_day=0.1 * r.sum() / nd, sol05_fix_day=(s - 0.0005).sum() / nd, sol05_stress_day=stress(r).sum() / nd,
                dd05=dd, worst05=day.min(), pos_days=int((day > 0).sum()), crash_share=(r < -0.4).mean() if len(x) else np.nan,
                ce_share=ce.mean() if len(x) else np.nan, ce_sol05=s[ce].sum(), ce_pnl_share=s[ce].sum() / s.sum() if s.sum() > 0 else np.nan,
                tp_share=(x.why == 'take profit').mean() if len(x) else np.nan)

rows, qrows, picks = [], [], []
for (v, seed), fl in sorted(runs.items()):
    if len(fl) < len(ALLDAYS):
        print('incomplete', v, seed, len(fl)); continue
    S = pd.concat([pd.read_parquet(f) for f in fl], ignore_index=True)
    S = S.join(T.drop(columns='day'), on='mint')
    assert S.ret.notna().all()
    for o, P in options(v, S).items():
        picks.append(P[['mint', 'ts', 'day', 'ret', 'qgroup', 'curve_end', 'why', 's']].assign(option=o, seed=seed))
        for per, (a, b) in PER.items():
            pdays = [d for d in ALLDAYS if a <= d <= b]
            Pp = P[(P.day >= a) & (P.day <= b)]
            rows.append(dict(option=o, seed=seed, period=per, **stats(Pp, pdays)))
            if per in ('VAL', 'TEST', 'RECENT', 'ALL'):
                for q, g in Pp.groupby('qgroup'):
                    qrows.append(dict(option=o, seed=seed, period=per, qgroup=q, **stats(g, pdays)))
G = pd.DataFrame(rows); G.to_csv(f'{R}/grid_runs.csv', index=False)
Q = pd.DataFrame(qrows); Q.to_csv(f'{R}/qgroup_runs.csv', index=False)
pk = pd.concat(picks, ignore_index=True); pk.to_parquet(f'{R}/picks.parquet')
M = ['buys_day', 'pct_buy', 'sol05_day', 'sol10_day', 'sol05_fix_day', 'sol05_stress_day', 'dd05', 'worst05', 'pos_days',
     'crash_share', 'ce_share', 'ce_pnl_share', 'tp_share']
A = G.groupby(['option', 'period'])[M].mean()
A = A.join(G.groupby(['option', 'period'])[['sol05_day', 'dd05', 'pct_buy']].agg(['min', 'max']).set_axis(
    ['sol05_min', 'sol05_max', 'dd05_min', 'dd05_max', 'pct_min', 'pct_max'], axis=1)).join(G.groupby(['option', 'period']).seed.nunique().rename('seeds'))
A.reset_index().to_csv(f'{R}/grid.csv', index=False)
QA = Q.groupby(['option', 'period', 'qgroup'])[['buys_day', 'pct_buy', 'sol05_day', 'dd05', 'crash_share', 'ce_pnl_share']].mean()
QA.reset_index().to_csv(f'{R}/qgroup.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 2000); pd.set_option('display.max_columns', 40)
for per in PER:
    print(f'\n== {per}')
    print(A.xs(per, level='period')[['seeds', 'buys_day', 'pct_buy', 'pct_min', 'pct_max', 'sol05_day', 'sol05_min', 'sol05_max', 'sol10_day',
                                     'sol05_fix_day', 'sol05_stress_day', 'dd05', 'dd05_min', 'worst05', 'crash_share', 'ce_share',
                                     'ce_pnl_share']].round(4).to_string())
