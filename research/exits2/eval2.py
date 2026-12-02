"""Evaluate retrained-per-exit F1 models (wf2.py scores) vs BASE (rugwave F1 scores = the known baseline), seeds given.
Picks = s >= cut (yesterday's q98). ret/secs per pick from sim2.py under the rule's own exit (fallback stored ret/secs if
the mint has no recorded trade). Sizing: tiers 0.0425 x [0.5,1,1,1,2] on margin s - cut, edges = live edges for BASE,
quintiles of TUNE picks' margins (seeds pooled) for each retrained rule; plus flat 0.05. P&L = s*(ret+0.006) - 0.0006.
Max-5-open cap: a buy is skipped while 5 earlier buys are still open (entry ts+0.5, exit after secs).
    python eval2.py [--stage]     -> research/exits2/{runs.csv, summary.csv, picks.parquet, report.txt}"""
import glob, heapq, os, sys, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/exits2'; O = '/root/aiden-bot/research/exits2'; RW = '/root/aiden-bot/research/rugwave'
SUF = os.environ.get('SUF', '')
SEEDS = [int(x) for x in os.environ.get('SEEDS', '1,2').split(',')]
LIVE_EDGES = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MULT = np.array([0.5, 1, 1, 1, 2])
TUNE = ('2026-10-30', '2026-11-16'); TEST = ('2026-11-17', '2026-11-25')
NAME = {'BASE': '+30/-20/2m (now)', 'A': '+100/-60/2m', 'B': '+100/-60/5m', 'C': '+50/-30/5m', 'D': '+30/-20/5m'}
OLD = {'BASE': 'TP+30 SL-20 120s', 'A': 'TP+100 SL-60 120s', 'B': 'TP+100 SL-60 300s', 'C': 'TP+50 SL-30 300s', 'D': 'TP+30 SL-20 300s'}
DAYS = pd.date_range('2026-10-30', '2026-11-25').strftime('%Y-%m-%d').tolist()

T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint', 'ts', 'ret', 'secs', 'why'])
SM = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/sim/*.parquet'))])
T = T.merge(SM, on='mid', how='left').set_index('mint')

def load(rule, seed):
    fs = [f'{RW}/scores/F1_s{seed}_{d}.parquet' if rule == 'BASE' else f'{S}/scores/{rule}_s{seed}_{d}.parquet' for d in DAYS]
    if not all(os.path.exists(f) for f in fs): return None
    P = pd.concat([pd.read_parquet(f) for f in fs]); P = P[P.s >= P.cut].copy()
    P['rule'] = rule; P['seed'] = seed
    J = T.loc[P.mint]
    P['ts'] = J.ts.to_numpy(float)
    P['ret'] = J[f'ret_{rule}'].fillna(J.ret).to_numpy(); P['secs'] = J[f'secs_{rule}'].fillna(J.secs).to_numpy()
    P['why'] = J[f'why_{rule}'].to_numpy(); P['grad'] = J[f'grad_{rule}'].astype(float).fillna(0).astype(bool).to_numpy()
    P['ret_now'] = J.ret_BASE.fillna(J.ret).to_numpy()
    return P.sort_values('ts').reset_index(drop=True)

def cap_keep(ts, secs, k=5):
    keep = np.ones(len(ts), bool); h = []
    for i in range(len(ts)):
        t = ts[i] + 0.5
        while h and h[0] <= t: heapq.heappop(h)
        if len(h) >= k: keep[i] = False; continue
        heapq.heappush(h, ts[i] + 0.5 + secs[i])
    return keep

def stats(K, pdays):
    sol = K.sol.to_numpy(); ret = K.ret.to_numpy()
    c = np.cumsum(sol); dd = float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
    dsum = K.groupby('day').sol.sum().reindex(pdays).fillna(0)
    return dict(sol_day=sol.sum() / len(pdays), dd=dd, worst=float(dsum.min()), n=len(K) / len(pdays), win=(ret > 0).mean(),
                avg_win=ret[ret > 0].mean(), avg_loss=ret[ret <= 0].mean(), rug=(ret < -0.4).mean(), hold=K.secs.mean(),
                tp=(K.why == 0).mean(), grad=K.grad.mean())

P = {}
for rule in NAME:
    for seed in SEEDS:
        x = load(rule, seed)
        if x is not None: P[(rule, seed)] = x
rules = [r for r in NAME if all((r, s) in P for s in SEEDS)]
print('complete rules:', rules)
EDG = {}
for rule in rules:
    if rule == 'BASE': EDG[rule] = LIVE_EDGES; continue
    m = pd.concat([P[(rule, s)] for s in SEEDS]); m = m[(m.day >= TUNE[0]) & (m.day <= TUNE[1])]
    EDG[rule] = np.quantile((m.s - m.cut).to_numpy(), [0.2, 0.4, 0.6, 0.8])
rows = []; allp = []
for (rule, seed), Y in P.items():
    if rule not in rules: continue
    Y['keep'] = cap_keep(Y.ts.to_numpy(), Y.secs.to_numpy())
    for sz in ('tiers', 'flat'):
        size = 0.0425 * MULT[np.searchsorted(EDG[rule], (Y.s - Y.cut).to_numpy(), 'left')] if sz == 'tiers' else np.full(len(Y), 0.05)
        Y['size'] = size; Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006
        if sz == 'tiers': allp.append(Y.copy())
        for per, (a, b) in (('TUNE', TUNE), ('TEST', TEST)):
            m = (Y.day >= a) & (Y.day <= b); pdays = [d for d in DAYS if a <= d <= b]
            for cap in (False, True):
                K = Y[m & Y.keep] if cap else Y[m]
                st = stats(K, pdays); st.update(rule=rule, seed=seed, size=sz, period=per, cap=cap,
                                                lost_day=(m.sum() - (m & Y.keep).sum()) / len(pdays) if cap else 0.0)
                rows.append(st)
G = pd.DataFrame(rows); G.to_csv(f'{O}/runs{SUF}.csv', index=False)
A = G.groupby(['rule', 'size', 'period', 'cap']).agg(sol_day=('sol_day', 'mean'), dd=('dd', 'mean'), dd_w=('dd', 'min'),
    worst=('worst', 'mean'), n=('n', 'mean'), win=('win', 'mean'), avg_win=('avg_win', 'mean'), avg_loss=('avg_loss', 'mean'),
    rug=('rug', 'mean'), hold=('hold', 'mean'), tp=('tp', 'mean'), grad=('grad', 'mean'), lost=('lost_day', 'mean')).reset_index()
A.to_csv(f'{O}/summary{SUF}.csv', index=False)
PK = pd.concat(allp); PK.drop(columns=['keep']).assign(keep_cap=PK.keep.values).to_parquet(f'{O}/picks{SUF}.parquet')
# old picks (research/exits grid_runs, same seeds, engine fill)
GR = pd.read_csv('/root/aiden-bot/research/exits/grid_runs.csv'); GR = GR[(GR.fill == 'slot') & GR.seed.isin(SEEDS)]

def g(rule, size, per, cap, col):
    return A[(A.rule == rule) & (A['size'] == size) & (A.period == per) & (A.cap == cap)][col].iloc[0]
HDR = f"{'rule':19s} {'TEST/d':>6s} {'DD':>5s} {'wDD':>5s} {'wDay':>5s} {'buy/d':>5s} {'win%':>4s} {'aWin':>4s} {'aLos':>4s} {'rug%':>4s} {'hold':>4s} {'capL':>4s} | {'TUNE/d':>6s} {'DD':>5s}"
def line(lab, rule, cap=True, size='tiers'):
    f = lambda per, c: g(rule, size, per, cap, c)
    return (f"{lab:19s} {f('TEST','sol_day'):+6.3f} {f('TEST','dd'):+5.2f} {f('TEST','dd_w'):+5.2f} {f('TEST','worst'):+5.2f} {f('TEST','n'):5.0f} "
            f"{f('TEST','win')*100:4.0f} {f('TEST','avg_win')*100:+4.0f} {f('TEST','avg_loss')*100:+4.0f} {f('TEST','rug')*100:4.0f} {f('TEST','hold'):4.0f} "
            f"{f('TEST','lost'):4.1f} | {f('TUNE','sol_day'):+6.3f} {f('TUNE','dd'):+5.2f}")
def oldline(rule, cap=True):
    x = GR[(GR.name == OLD[rule]) & (GR.cap == cap)]
    q = lambda per, c, fn='mean': getattr(x[x.period == per][c], fn)()
    return (f"{'  old picks':19s} {q('TEST','sol_day'):+6.3f} {q('TEST','dd'):+5.2f} {q('TEST','dd','min'):+5.2f} {q('TEST','worst'):+5.2f} {q('TEST','n'):5.0f} "
            f"{q('TEST','win')*100:4.0f} {q('TEST','avg_win')*100:+4.0f} {q('TEST','avg_loss')*100:+4.0f} {q('TEST','rug')*100:4.0f} {q('TEST','hold'):4.0f} "
            f"{q('TEST','lost_day'):4.1f} | {q('TUNE','sol_day'):+6.3f} {q('TUNE','dd'):+5.2f}")
order = sorted(rules, key=lambda r: -g(r, 'tiers', 'TEST', True, 'dd'))
out = []
out.append(f"SIMULATED. F1 retrained on each exit's own result, walk-forward daily, top 2% (yesterday's q98), seeds {SEEDS} (mean; wDD = worst seed).")
out.append("Tiers 0.0425 x [0.5,1,1,1,2], max 5 open (capL = buys/day skipped by the cap). TEST 17-25 Nov (9 d), TUNE 30 Oct-16 Nov (18 d).")
out.append("SOL/day, DD/wDay in SOL, win/aWin/aLos/rug in %, hold in s. 'old picks' = research/exits: current F1 picks, same exit.")
b = lambda per, c: g('BASE', 'tiers', per, False, c)
out.append(f"BASE no cap: TEST {b('TEST','sol_day'):+.3f}/day DD {b('TEST','dd'):+.3f} (worst seed {b('TEST','dd_w'):+.3f}); TUNE {b('TUNE','sol_day'):+.3f} DD {b('TUNE','dd'):+.3f}")
out.append('```'); out.append(HDR)
for r in order:
    out.append(line(NAME[r] + (' retr' if r != 'BASE' else ''), r))
    if r != 'BASE': out.append(oldline(r))
out.append('```')
out.append('Flat 0.05 SOL/buy, cap on:'); out.append('```'); out.append(HDR)
for r in order: out.append(line(NAME[r], r, size='flat'))
out.append('```')
out.append('No cap, tiers:'); out.append('```'); out.append(HDR)
for r in order: out.append(line(NAME[r], r, cap=False))
out.append('```')
tune_pick = sorted(rules, key=lambda r: (-round(g(r, 'tiers', 'TUNE', True, 'dd'), 3), -g(r, 'tiers', 'TUNE', True, 'sol_day')))[0]
out.append(f"TUNE choice (best TUNE max DD, then SOL/day): {NAME[tune_pick]} -> TEST {g(tune_pick,'tiers','TEST',True,'sol_day'):+.3f}/day DD {g(tune_pick,'tiers','TEST',True,'dd'):+.3f}")
for r in rules:
    if r != 'BASE': out.append(f"edges {r}: " + ', '.join(f'{e:.4f}' for e in EDG[r]))
txt = '\n'.join(out); print(txt)
open(f'{O}/report{SUF}.txt', 'w').write(txt + '\n')
if '--stage' in sys.argv:
    open(f'{S}/STAGE_1.txt', 'w').write(f"STAGE 1 - covers rules: {', '.join(NAME[r] for r in rules)} (all 27 days 30 Oct-25 Nov, seeds {SEEDS}); others still running\n" + txt + '\n')
