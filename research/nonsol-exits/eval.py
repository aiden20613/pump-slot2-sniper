"""Evaluate non-SOL exit rules: fixed picks (the current B/C models = rule BASE scores, every exit's simulated ret) and
retrained picks (each retrained rule's own scores, its own ret). Options: variant B / C x cutoff q98 / q99 / q99.8 of
LAST's established non-SOL scores; buys = ESTABLISHED quotes only. Seeds 11/22/33/44 (or SEEDS env).
P&L per buy at 0.05 SOL: 0.05*(ret+0.006) - 0.0006 - 0.00006 (ret at the engine's 0.1 scale already holds 0.0006);
swap scenarios: fix = -0.0005 SOL per trade, stress = 0.5% per leg. DD = max drawdown of the cumulative 0.05-SOL P&L
within the period (picks in ts order, start 0).
    python eval.py            -> grid_runs.csv, grid.csv, qgroup_runs.csv, picks.parquet, sol_f1.csv, eval.txt
"""
import glob, os, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/nonsol-exits')
from sim import RULES, LABEL, EXITS2
R = '/root/aiden-bot/research/nonsol-exits'
SEEDS = [int(x) for x in os.environ.get('SEEDS', '11,22,33,44').split(',')]
ALLD = pd.date_range('2026-10-30', '2026-11-29').strftime('%Y-%m-%d').tolist()
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-24'), 'EXT': ('2026-11-25', '2026-11-29'),
       'TEST+EXT': ('2026-11-17', '2026-11-29'), 'ALL': ('2026-10-30', '2026-11-29')}
for d in pd.date_range('2026-11-17', '2026-11-29').strftime('%Y-%m-%d'):
    PER[d[5:]] = (d, d)
CUTS = {'q98': 'cut98', 'q99': 'cut99', 'q99.8': 'cut998'}
def sol05(r): return 0.05 * (r + 0.006) - 0.0006 - 0.00006
def stress(r): return sol05(r) - 0.005 * 0.05 * (2 + r + 0.006)

T = pd.read_parquet(f'{R}/table.parquet', columns=['mint', 'ts', 'day', 'ret', 'why', 'secs', 'curve_end', 'qgroup',
                                                   'established', 'nonsol', 'recreated'])
ncop = T.mint.value_counts()
T = T[~T.recreated & T.nonsol].drop(columns=['recreated', 'nonsol'])
S = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{R}/sim/*.parquet'))])
S = S.drop_duplicates(['mint', 't0'], keep='first').rename(columns={'t0': 'ts'})
S = T[['mint', 'ts']].merge(S, on=['mint', 'ts'], how='left').set_index('mint')
T = T.set_index('mint')
# re-created mints: the dumped path may be the re-creation's (side table keyed by mint) -> no sim, stored ret used (see gate)
S.loc[T.index.map(ncop).to_numpy() > 1] = np.nan
S = S.drop(columns='ts')
print(f'non-SOL first copies {len(T)}, with a simulated path {S.ret_tp30_sl20_120.notna().mean()*100:.3f}%')
assert S.ret_tp30_sl20_120.notna().mean() > 0.999
WHY = {'take profit': 0, 'stop loss': 1, 'time limit': 2}

def rule_cols(rule):
    """ret/why/secs/curve_end of every non-SOL launch under the rule (the current rule = stored engine values)."""
    if rule == 'tp30_sl20_120':
        return pd.DataFrame({'ret': T.ret, 'why': T.why.map(WHY), 'secs': T.secs, 'ce': T.curve_end}, index=T.index)
    return pd.DataFrame({'ret': S[f'ret_{rule}'].fillna(T.ret), 'why': S[f'why_{rule}'], 'secs': S[f'secs_{rule}'],
                         'ce': S[f'ce_{rule}'].astype(float).fillna(0).astype(bool)}, index=T.index)
RC = {r: rule_cols(r) for r in RULES}

def load_scores(rule, v, seed):
    fs = [f'{R}/scores/{rule}/{v}_s{seed}_{d}.parquet' for d in ALLD]
    if not all(os.path.exists(f) for f in fs): return None
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)

def stats(x, pdays):
    x = x.sort_values('ts'); r = x.ret.to_numpy(); s = sol05(r); y = np.cumsum(s)
    dd = float(min(0.0, (y - np.maximum.accumulate(np.r_[0, y])[1:]).min())) if len(y) else 0.0
    day = pd.Series(s, index=x.day.values).groupby(level=0).sum().reindex(pdays).fillna(0)
    nd = len(pdays); ce = x.ce.to_numpy(bool); n = len(x)
    return dict(buys=n, buys_day=n / nd, pct_buy=r.mean() * 100 if n else np.nan, sol05_day=s.sum() / nd,
                sol10_day=0.1 * r.sum() / nd, sol05_fix_day=(s - 0.0005).sum() / nd, sol05_stress_day=stress(r).sum() / nd,
                dd05=dd, worst05=day.min(), pos_days=int((day > 0).sum()),
                win=(r > 0).mean() if n else np.nan, avg_win=r[r > 0].mean() if (r > 0).any() else np.nan,
                avg_loss=r[r <= 0].mean() if (r <= 0).any() else np.nan, crash_share=(r < -0.4).mean() if n else np.nan,
                hold=x.secs.mean() if n else np.nan, tp_share=(x.why == 0).mean() if n else np.nan,
                ce_share=ce.mean() if n else np.nan, ce_sol05=s[ce].sum(), ce_pnl_share=s[ce].sum() / s.sum() if s.sum() > 0 else np.nan)

def picks_of(sc, cutname):
    sc = sc[sc.s >= sc[cutname]]
    est = T.established.reindex(sc.mint).to_numpy(bool)
    return sc[est]

rows, qrows, picks = [], [], []
def add(src, rule, v, q, seed, P):
    P = P.copy()
    J = RC[rule].loc[P.mint]
    P['ret'] = J.ret.to_numpy(); P['why'] = J.why.to_numpy(); P['secs'] = J.secs.to_numpy(); P['ce'] = J.ce.to_numpy()
    P['ts'] = T.ts.reindex(P.mint).to_numpy(); P['qgroup'] = T.qgroup.reindex(P.mint).to_numpy()
    picks.append(P[['mint', 'ts', 'day', 'ret', 'why', 'secs', 'ce', 'qgroup', 's']].assign(src=src, rule=rule, variant=v, q=q, seed=seed))
    for per, (a, b) in PER.items():
        pdays = [d for d in ALLD if a <= d <= b]; Pp = P[(P.day >= a) & (P.day <= b)]
        rows.append(dict(src=src, rule=rule, variant=v, q=q, seed=seed, period=per, **stats(Pp, pdays)))
        if per in ('TUNE', 'TEST', 'EXT', 'TEST+EXT'):
            for g, x in Pp.groupby('qgroup'):
                qrows.append(dict(src=src, rule=rule, variant=v, q=q, seed=seed, period=per, qgroup=g, **stats(x, pdays)))

retrained = sorted(os.path.basename(d) for d in glob.glob(f'{R}/scores/*') if os.path.isdir(d))
for v in ('B', 'C', 'Bsh', 'Csh'):
    for seed in SEEDS:
        base = load_scores('BASE', v, seed)
        for q, cn in CUTS.items():
            if base is not None and not v.endswith('sh'):
                P = picks_of(base, cn)
                for rule in RULES: add('fixed', rule, v, q, seed, P)
            for rule in retrained:
                if rule == 'BASE': continue
                sc = load_scores(rule, v, seed)
                if sc is None: continue
                add('retrained' if not v.endswith('sh') else 'shuffled', rule, v.replace('sh', ''), q, seed, picks_of(sc, cn))
G = pd.DataFrame(rows); G.to_csv(f'{R}/grid_runs.csv', index=False)
Q = pd.DataFrame(qrows); Q.to_csv(f'{R}/qgroup_runs.csv', index=False)
pd.concat(picks, ignore_index=True).to_parquet(f'{R}/picks.parquet')
M = ['buys_day', 'pct_buy', 'sol05_day', 'sol10_day', 'sol05_fix_day', 'sol05_stress_day', 'dd05', 'worst05', 'pos_days', 'win',
     'avg_win', 'avg_loss', 'crash_share', 'hold', 'tp_share', 'ce_share', 'ce_pnl_share']
K = ['src', 'rule', 'variant', 'q', 'period']
A = G.groupby(K)[M].mean()
A = A.join(G.groupby(K).agg(sol05_min=('sol05_day', 'min'), sol05_max=('sol05_day', 'max'), dd05_worst=('dd05', 'min'),
                            dd05_best=('dd05', 'max'), worst05_min=('worst05', 'min'), pct_min=('pct_buy', 'min'),
                            pct_max=('pct_buy', 'max'), seeds=('seed', 'nunique')))
A.reset_index().to_csv(f'{R}/grid.csv', index=False)
QA = Q.groupby(K + ['qgroup'])[['buys_day', 'pct_buy', 'sol05_day', 'dd05', 'crash_share', 'ce_pnl_share', 'win', 'hold']].mean()
QA.reset_index().to_csv(f'{R}/qgroup.csv', index=False)

# ---- SOL F1 (live bot, SOL launches, +30/-20/2m) on the same days
PL = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'day', 'ret', 'secs', 'why', 'gap']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
                if '2026-10-30' <= os.path.basename(f)[:10] <= '2026-11-29'], ignore_index=True)
PL = PL.drop_duplicates('mint', keep='first').set_index('mint')
srow = []
for seed in SEEDS:
    fs = [f'/root/aiden-bot/research/nonsol-live/scores/A_s{seed}_{d}.parquet' for d in ALLD if d <= '2026-11-24'] + \
         [f'{R}/scores_sol/A_s{seed}_{d}.parquet' for d in ALLD if d >= '2026-11-25']
    if not all(os.path.exists(f) for f in fs): continue
    X = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    X = X[(X.set == 'SOL') & (X.s >= X.cut_sol98)].copy()
    J = PL.loc[X.mint]; X['ret'] = J.ret.to_numpy(); X['ts'] = J.ts.to_numpy(); X['secs'] = J.secs.to_numpy()
    X['why'] = J.why.map(WHY).to_numpy(); X['ce'] = False; X = X[X.ret.notna()]
    picks.append(X[['mint', 'ts', 'day', 'ret', 'why', 'secs', 'ce', 's']].assign(src='sol', rule='tp30_sl20_120', variant='SOL F1', q='q98', seed=seed, qgroup='SOL'))
    for per, (a, b) in PER.items():
        pdays = [d for d in ALLD if a <= d <= b]
        srow.append(dict(seed=seed, period=per, **stats(X[(X.day >= a) & (X.day <= b)], pdays)))
SF = pd.DataFrame(srow); SF.to_csv(f'{R}/sol_f1_runs.csv', index=False)
pd.concat(picks, ignore_index=True).to_parquet(f'{R}/picks.parquet')
if len(SF):
    SA = SF.groupby('period')[M].mean().join(SF.groupby('period').agg(dd05_worst=('dd05', 'min'), seeds=('seed', 'nunique')))
    SA.reset_index().to_csv(f'{R}/sol_f1.csv', index=False)
print('runs', len(G), 'retrained rules', retrained, 'sol f1 seeds', SF.seed.nunique() if len(SF) else 0)
