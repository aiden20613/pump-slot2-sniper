"""exits3 evaluation (same maths as exits2/eval2.py).
Picks = s >= cut (yesterday's q98). ret/secs per pick = sim3 result under the rule (fallback: stored ret/secs if the mint has
no recorded trade after entry). Tiers 0.0425 x [0.5,1,1,1,2] on margin s - cut; edges = live edges for the current model's
picks, TUNE-margin quintiles (seeds pooled) for retrained models. P&L = size*(ret+0.006) - 0.0006. Max 5 open: a buy is
skipped while 5 earlier buys are still open (entry ts+0.5, exit after secs).
Periods: TUNE 30 Oct-16 Nov (18 d), TEST 17-25 Nov (9 d), NEW 26-29 Nov (4 d, unseen; current-model scores from wf3 STORED).
    python eval3.py base     -> baseline reproduction (stored ret, tiers, no cap)
    python eval3.py stage1   -> stage1_runs.csv, stage1_summary.csv, STAGE_1.txt  (60 rules on the current F1 picks)
    python eval3.py stage2 RULE,RULE,...  -> stage2_*.csv, picks2.parquet, STAGE_2.txt
"""
import glob, heapq, os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/exits3')
from sim3 import RULES, CODES, code
O = '/root/aiden-bot/research/exits3'; S = f'{O}/cache'; RW = '/root/aiden-bot/research/rugwave'
SUF = os.environ.get('SUF', '')
SEEDS = [int(x) for x in os.environ.get('SEEDS', '1,2,3,4').split(',')]
LIVE_EDGES = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MULT = np.array([0.5, 1, 1, 1, 2])
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-11-29')}
DAYS = pd.date_range('2026-10-30', '2026-11-29').strftime('%Y-%m-%d').tolist()
NOW = 't30s20h120'
def nice(c):
    if c in ('BASE', 'STORED'): return '+30/-20/120s stored'
    tp, rest = c[1:].split('s'); sl, h = rest.split('h'); return f'+{tp}/-{sl}/{h}s'

T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint', 'ts', 'ret', 'secs'])
SIM = None; COLS = None
def sim():
    global SIM
    if SIM is None:
        cols = None if COLS is None else ['mid'] + [f'{k}_{r}' for r in COLS for k in ('ret', 'why', 'secs', 'grad')]
        SM = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob(f'{S}/sim/*.parquet')) if f[-18:-8] >= '2026-10-30'])
        SIM = T[T.mid.isin(SM.mid) | (T.ts >= 1761782400)].merge(SM, on='mid', how='left').set_index('mint')
    return SIM

def scores(model, seed):
    """model 'F1' = current model (rugwave scores to 25 Nov + wf3 STORED 26-29 Nov), else wf3 retrained rule."""
    P = []
    for d in DAYS:
        if model == 'F1':
            f = f'{RW}/scores/F1_s{seed}_{d}.parquet'
            if not os.path.exists(f): f = f'{S}/scores/STORED_s{seed}_{d}.parquet'
        else: f = f'{S}/scores/{model}_s{seed}_{d}.parquet'
        if os.path.exists(f): P.append(pd.read_parquet(f))
    P = pd.concat(P); P = P[P.s >= P.cut].copy(); P['seed'] = seed
    return P

def attach(P, rule):
    J = (T.set_index('mint') if rule == 'STORED' else sim()).loc[P.mint]
    P = P.copy(); P['ts'] = J.ts.to_numpy(float)
    if rule == 'STORED':
        P['ret'] = J.ret.to_numpy(); P['secs'] = J.secs.to_numpy(); P['why'] = -1; P['grad'] = False
    else:
        P['ret'] = J[f'ret_{rule}'].fillna(J.ret).to_numpy(); P['secs'] = J[f'secs_{rule}'].fillna(J.secs).to_numpy()
        P['why'] = J[f'why_{rule}'].fillna(-1).to_numpy(); P['grad'] = J[f'grad_{rule}'].astype(float).fillna(0).astype(bool).to_numpy()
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
                tp=(K.why == 0).mean(), sl=(K.why == 1).mean(), grad=K.grad.mean())

def evaluate(P, edges, cap_opts=(True,)):
    """P = picks of one (model, rule, seed) with ret/secs; returns rows per period x cap and the sized picks."""
    P = P.copy(); P['keep'] = cap_keep(P.ts.to_numpy(), P.secs.to_numpy())
    P['size'] = 0.0425 * MULT[np.searchsorted(edges, (P.s - P.cut).to_numpy(), 'left')]
    P['sol'] = P['size'] * (P.ret + 0.006) - 0.0006
    rows = []
    for per, (a, b) in PER.items():
        m = (P.day >= a) & (P.day <= b); pdays = [d for d in DAYS if a <= d <= b]
        if not m.any(): continue
        for cap in cap_opts:
            K = P[m & P.keep] if cap else P[m]
            st = stats(K, pdays); st.update(period=per, cap=cap, lost=(m.sum() - (m & P.keep).sum()) / len(pdays) if cap else 0.0)
            rows.append(st)
    return rows, P

AGG = dict(sol_day=('sol_day', 'mean'), dd=('dd', 'mean'), dd_w=('dd', 'min'), worst=('worst', 'mean'), n=('n', 'mean'),
           win=('win', 'mean'), avg_win=('avg_win', 'mean'), avg_loss=('avg_loss', 'mean'), rug=('rug', 'mean'),
           hold=('hold', 'mean'), tp=('tp', 'mean'), sl=('sl', 'mean'), lost=('lost', 'mean'))

def fmt_row(lab, A, key, pers=('TUNE', 'TEST', 'NEW')):
    s = f'{lab:20s}'
    for per in pers:
        x = A.get((key, per))
        if x is None: s += ' |   n/a'; continue
        if per == 'TUNE' or per == 'TEST':
            s += f" | {x['sol_day']:+.3f} {x['dd']:+.2f} {x['dd_w']:+.2f} {x['worst']:+.2f}"
        else:
            s += f" | {x['sol_day']:+.3f} {x['dd']:+.2f}"
    return s

def base():
    rows = []
    for seed in SEEDS:
        P = attach(scores('F1', seed), 'STORED')
        r, _ = evaluate(P, LIVE_EDGES, cap_opts=(False, True))
        for x in r: x.update(seed=seed); rows.append(x)
        if glob.glob(f'{S}/sim/*.parquet'):
            P2 = attach(scores('F1', seed), NOW)
            r, _ = evaluate(P2, LIVE_EDGES, cap_opts=(False, True))
            for x in r: x.update(seed=seed, src='sim'); rows.append(x)
    G = pd.DataFrame(rows); G['src'] = G.get('src', pd.Series(index=G.index)).fillna('stored')
    A = G.groupby(['src', 'period', 'cap']).agg(**AGG).reset_index()
    pd.set_option('display.width', 250); print(A.round(3).to_string())
    G.to_csv(f'{O}/base_runs.csv', index=False); A.to_csv(f'{O}/base_summary.csv', index=False)

def stage1():
    rows = []
    for seed in SEEDS:
        P0 = scores('F1', seed)
        for rule in CODES:
            r, _ = evaluate(attach(P0, rule), LIVE_EDGES, cap_opts=(True,))
            for x in r: x.update(seed=seed, rule=rule); rows.append(x)
        print('seed', seed, 'done', flush=True)
    G = pd.DataFrame(rows); G.to_csv(f'{O}/stage1_runs.csv', index=False)
    A = G.groupby(['rule', 'period']).agg(**AGG).reset_index(); A.to_csv(f'{O}/stage1_summary.csv', index=False)
    report1(G, A)

def report1(G, A):
    W = A.pivot(index='rule', columns='period')
    tune_dd = W[('dd', 'TUNE')]; tune_sol = W[('sol_day', 'TUNE')]
    order = sorted(W.index, key=lambda r: (-round(tune_dd[r], 3), -tune_sol[r]))
    # seeds where rule beats NOW on DD
    piv = G.pivot_table(index=['rule', 'seed'], columns='period', values='dd')
    def beat(r, per): return int(sum(piv.loc[(r, s), per] > piv.loc[(NOW, s), per] for s in SEEDS))
    L = []
    L.append('STAGE 1 - TIGHT exits on the CURRENT F1 picks (model trained for +30/-20/120 s; not retrained = a screen). SIMULATED.')
    L.append('4 seeds (mean; wDD = worst seed), F1 top 2% (yesterday\'s q98), tiers 0.0425x[0.5,1,1,1,2] (live edges), max 5 open.')
    L.append('TUNE 30 Oct-16 Nov (18 d) | TEST 17-25 Nov (9 d) | NEW 26-29 Nov (4 d, unseen). SOL/day, DD/worst day in SOL.')
    L.append('Ranked on TUNE only: TUNE max DD (mean of seeds), then TUNE SOL/day. dd+ = seeds (of 4) with smaller DD than now.')
    L.append('```')
    L.append(f"{'#':>2s} {'exit':14s} {'TUNE/d':>6s} {'DD':>5s} {'wDD':>5s} {'wDay':>5s} {'dd+':>3s} | {'TEST/d':>6s} {'DD':>5s} {'wDD':>5s} {'wDay':>5s} {'dd+':>3s} | "
             f"{'NEW/d':>6s} {'DD':>5s} | {'buy/d':>5s} {'win%':>4s} {'aWin':>4s} {'aLos':>4s} {'rug%':>4s} {'TP%':>3s} {'hold':>4s} {'capL':>4s}")
    def ln(i, r):
        g = lambda c, p: W[(c, p)][r]
        new = f"{g('sol_day','NEW'):+6.3f} {g('dd','NEW'):+5.2f}" if ('sol_day', 'NEW') in W.columns and not np.isnan(g('sol_day', 'NEW')) else f"{'n/a':>6s} {'':>5s}"
        return (f"{i:>2} {nice(r):14s} {g('sol_day','TUNE'):+6.3f} {g('dd','TUNE'):+5.2f} {g('dd_w','TUNE'):+5.2f} {g('worst','TUNE'):+5.2f} {beat(r,'TUNE'):>3d} | "
                f"{g('sol_day','TEST'):+6.3f} {g('dd','TEST'):+5.2f} {g('dd_w','TEST'):+5.2f} {g('worst','TEST'):+5.2f} {beat(r,'TEST'):>3d} | {new} | "
                f"{g('n','TEST'):5.0f} {g('win','TEST')*100:4.0f} {g('avg_win','TEST')*100:+4.0f} {g('avg_loss','TEST')*100:+4.0f} {g('rug','TEST')*100:4.1f} "
                f"{g('tp','TEST')*100:3.0f} {g('hold','TEST'):4.0f} {g('lost','TEST'):4.1f}")
    for i, r in enumerate(order[:15], 1): L.append(ln(i, r))
    if NOW not in order[:15]: L.append(ln(order.index(NOW) + 1, NOW))
    L.append('```')
    L.append('(buy/d .. capL columns = TEST period; capL = buys/day skipped by the 5-open cap)')
    nb = [r for r in W.index if r != NOW and W[('dd', 'TUNE')][r] > W[('dd', 'TUNE')][NOW] and W[('dd', 'TEST')][r] > W[('dd', 'TEST')][NOW]
          and W[('sol_day', 'TUNE')][r] >= 0.9 * W[('sol_day', 'TUNE')][NOW] and W[('sol_day', 'TEST')][r] >= 0.9 * W[('sol_day', 'TEST')][NOW]]
    L.append(f"Exits with smaller mean DD than now on BOTH TUNE and TEST and >= 90% of now's profit in both: {len(nb)} "
             + (', '.join(nice(r) for r in nb) if nb else ''))
    # full grid compact: TUNE / TEST SOL/day and DD per hold
    L.append('Full grid (TUNE SOL/day / TUNE DD / TEST SOL/day / TEST DD), rows TP, columns SL:')
    for h in (30, 60, 120):
        L.append(f'hold {h}s'); L.append('```')
        L.append('TP\\SL ' + ''.join(f'{"-"+str(sl):>26s}' for sl in (10, 15, 20, 30)))
        for tp in (15, 20, 25, 30, 40):
            s = f'+{tp:<4d} '
            for sl in (10, 15, 20, 30):
                r = code(tp, sl, h); g = lambda c, p: W[(c, p)][r]
                s += f"  {g('sol_day','TUNE'):+.2f}/{g('dd','TUNE'):+.2f}/{g('sol_day','TEST'):+.2f}/{g('dd','TEST'):+.2f}"
            L.append(s)
        L.append('```')
    txt = '\n'.join(L); print(txt)
    open(f'{O}/STAGE_1.txt', 'w').write(txt + '\n')
    os.makedirs('/root/.hermes/cache/scratch/exits3', exist_ok=True)
    open('/root/.hermes/cache/scratch/exits3/STAGE_1.txt', 'w').write(txt + '\n')
    pd.Series(order).to_csv(f'{O}/stage1_order.csv', index=False)

def stage2(rules):
    global COLS
    COLS = sorted(set([NOW] + [r for r in rules if r != 'BASE']))
    rows = []; allp = []
    models = ['BASE'] + [r for r in rules if r != 'BASE']
    loaded = {}
    for m in models:
        for seed in SEEDS:
            loaded[(m, seed)] = attach(scores('F1', seed), NOW) if m == 'BASE' else attach(scores(m, seed), m)
    EDG = {}
    for m in models:
        if m == 'BASE': EDG[m] = LIVE_EDGES; continue
        x = pd.concat([loaded[(m, s)] for s in SEEDS]); x = x[(x.day >= PER['TUNE'][0]) & (x.day <= PER['TUNE'][1])]
        EDG[m] = np.quantile((x.s - x.cut).to_numpy(), [0.2, 0.4, 0.6, 0.8])
    for m in models:
        for seed in SEEDS:
            r, P = evaluate(loaded[(m, seed)], EDG[m], cap_opts=(True, False))
            for x in r: x.update(seed=seed, rule=m); rows.append(x)
            P['rule'] = m; allp.append(P)
    G = pd.DataFrame(rows); G.to_csv(f'{O}/stage2_runs{SUF}.csv', index=False)
    A = G.groupby(['rule', 'period', 'cap']).agg(**AGG).reset_index(); A.to_csv(f'{O}/stage2_summary{SUF}.csv', index=False)
    PK = pd.concat(allp); PK.to_parquet(f'{O}/picks2{SUF}.parquet')
    S1 = pd.read_csv(f'{O}/stage1_summary.csv')
    Ac = A[A.cap]; W = Ac.pivot(index='rule', columns='period')
    piv = G[G.cap].pivot_table(index=['rule', 'seed'], columns='period', values='dd')
    def beat(r, per): return int(sum(piv.loc[(r, s), per] > piv.loc[('BASE', s), per] for s in SEEDS))
    L = []
    L.append(f'STAGE 2 - F1 RETRAINED on each exit\'s own result (fair test), walk-forward daily, seeds {SEEDS} (mean; wDD = worst seed). SIMULATED.')
    L.append('Top 2% (yesterday\'s q98), tiers 0.0425x[0.5,1,1,1,2] (edges refit on TUNE margin quintiles; BASE = live model + live edges), max 5 open.')
    L.append('TUNE 30 Oct-16 Nov | TEST 17-25 Nov | NEW 26-29 Nov (unseen, never looked at before). dd+ = seeds (of 4) with smaller DD than BASE.')
    L.append('"old" rows = same exit on the current (un-retrained) F1 picks, from stage 1.')
    L.append('```')
    L.append(f"{'exit':18s} {'TUNE/d':>6s} {'DD':>5s} {'wDD':>5s} {'wDay':>5s} {'dd+':>3s} | {'TEST/d':>6s} {'DD':>5s} {'wDD':>5s} {'wDay':>5s} {'dd+':>3s} | "
             f"{'NEW/d':>6s} {'DD':>5s} {'dd+':>3s} | {'buy/d':>5s} {'win%':>4s} {'aWin':>4s} {'aLos':>4s} {'rug%':>4s} {'hold':>4s} {'capL':>4s}")
    order = sorted(models, key=lambda r: (-round(W[('dd', 'TUNE')][r], 3), -W[('sol_day', 'TUNE')][r]))
    for r in order:
        g = lambda c, p: W[(c, p)][r]
        lab = '+30/-20/120 NOW' if r == 'BASE' else nice(r) + ' retr'
        L.append(f"{lab:18s} {g('sol_day','TUNE'):+6.3f} {g('dd','TUNE'):+5.2f} {g('dd_w','TUNE'):+5.2f} {g('worst','TUNE'):+5.2f} {beat(r,'TUNE') if r!='BASE' else '-':>3} | "
                 f"{g('sol_day','TEST'):+6.3f} {g('dd','TEST'):+5.2f} {g('dd_w','TEST'):+5.2f} {g('worst','TEST'):+5.2f} {beat(r,'TEST') if r!='BASE' else '-':>3} | "
                 f"{g('sol_day','NEW'):+6.3f} {g('dd','NEW'):+5.2f} {beat(r,'NEW') if r!='BASE' else '-':>3} | "
                 f"{g('n','TEST'):5.0f} {g('win','TEST')*100:4.0f} {g('avg_win','TEST')*100:+4.0f} {g('avg_loss','TEST')*100:+4.0f} {g('rug','TEST')*100:4.1f} {g('hold','TEST'):4.0f} {g('lost','TEST'):4.1f}")
        if r != 'BASE':
            o = S1[S1.rule == r].set_index('period')
            L.append(f"{'  old picks':18s} {o.sol_day['TUNE']:+6.3f} {o.dd['TUNE']:+5.2f} {o.dd_w['TUNE']:+5.2f} {o.worst['TUNE']:+5.2f} {'':>3s} | "
                     f"{o.sol_day['TEST']:+6.3f} {o.dd['TEST']:+5.2f} {o.dd_w['TEST']:+5.2f} {o.worst['TEST']:+5.2f} {'':>3s} | "
                     + (f"{o.sol_day['NEW']:+6.3f} {o.dd['NEW']:+5.2f}" if 'NEW' in o.index else f"{'n/a':>6s} {'':>5s}"))
    L.append('```')
    L.append('(buy/d .. capL = TEST period, cap on)')
    pick = order[0]
    b = lambda c, p, r: W[(c, p)][r]
    L.append(f"TUNE choice (best TUNE max DD, then TUNE SOL/day): {'+30/-20/120 (now)' if pick == 'BASE' else nice(pick)} -> TEST {b('sol_day','TEST',pick):+.3f}/day DD {b('dd','TEST',pick):+.3f}; NEW {b('sol_day','NEW',pick):+.3f}/day DD {b('dd','NEW',pick):+.3f}")
    ok = []
    for r in models:
        if r == 'BASE': continue
        c = (b('dd', 'TUNE', r) > b('dd', 'TUNE', 'BASE') and b('dd', 'TEST', r) > b('dd', 'TEST', 'BASE') and beat(r, 'TUNE') >= 3 and beat(r, 'TEST') >= 3
             and b('sol_day', 'TUNE', r) >= 0.9 * b('sol_day', 'TUNE', 'BASE') and b('sol_day', 'TEST', r) >= 0.9 * b('sol_day', 'TEST', 'BASE'))
        if c: ok.append(r)
    L.append('Honest check (smaller DD than now on TUNE AND TEST, >= 3/4 seeds each, profit >= 90% of now in both): '
             + (', '.join(nice(r) for r in ok) if ok else 'NONE'))
    L.append('No cap (tiers):'); L.append('```')
    Wn = A[~A.cap].pivot(index='rule', columns='period')
    for r in order:
        g = lambda c, p: Wn[(c, p)][r]
        lab = '+30/-20/120 NOW' if r == 'BASE' else nice(r) + ' retr'
        L.append(f"{lab:18s} TUNE {g('sol_day','TUNE'):+6.3f} {g('dd','TUNE'):+5.2f} | TEST {g('sol_day','TEST'):+6.3f} {g('dd','TEST'):+5.2f} | NEW {g('sol_day','NEW'):+6.3f} {g('dd','NEW'):+5.2f}")
    L.append('```')
    for r in models:
        if r != 'BASE': L.append(f"edges {nice(r)}: " + ', '.join(f'{e:.4f}' for e in EDG[r]))
    txt = '\n'.join(L); print(txt)
    open(f'{O}/STAGE_2{SUF}.txt', 'w').write(txt + '\n')
    if not SUF: open('/root/.hermes/cache/scratch/exits3/STAGE_2.txt', 'w').write(txt + '\n')
    pd.Series(order).to_csv(f'{O}/stage2_order{SUF}.csv', index=False)

if __name__ == '__main__':
    if sys.argv[1] == 'stage2': stage2(sys.argv[2].split(','))
    else: {'base': base, 'stage1': stage1}[sys.argv[1]]()
