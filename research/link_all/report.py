"""link_all report: SUF=<suffix of runs_v1f_/runs_paper_ files> python report.py -> report_<SUF>.txt (also printed)
Pass rule (Aiden): per seed, smaller max DD than the model's own baseline in BOTH TUNE and TEST; pass if >= 3 of 4 seeds
AND TUNE+TEST profit (sum over seeds) >= 90% of the baseline's."""
import os, json, glob
import numpy as np, pandas as pd
P = '/root/aiden-bot/research/link_all'; SUF = os.environ.get('SUF', 'final')
PERS = ['TUNE', 'TEST', 'NEW', 'D2_6']; PN = {'TUNE': 'TUNE', 'TEST': 'TEST', 'NEW': 'NEW', 'D2_6': '2-6 Dec*'}
out = []
def p(s=''): out.append(s)

def passrule(R, v, b):
    seeds = sorted(set(R[R['var'] == v].seed) & set(R[R['var'] == b].seed))
    n = 0; det = []
    def g(m, q, k): return R[(R['var'] == m) & (R.per == q) & (R.seed == k)]
    for k in seeds:
        ok = all(g(v, q, k).dd.iloc[0] > g(b, q, k).dd.iloc[0] + 1e-12 for q in ('TUNE', 'TEST'))
        n += ok; det.append(f's{k}:{"Y" if ok else "n"}')
    pr = lambda m: R[(R['var'] == m) & R.per.isin(['TUNE', 'TEST']) & R.seed.isin(seeds)].sol.sum()
    pct = 100 * pr(v) / pr(b) if pr(b) > 0 else (float('inf') if pr(v) > pr(b) else float('-inf'))
    need = 3 if len(seeds) == 4 else None
    verdict = ('PASS' if n >= 3 and pct >= 90 else 'FAIL') + ('' if pr(b) > 0 else f' (baseline TUNE+TEST profit {pr(b):+.2f} SOL <= 0: % not meaningful)') if len(seeds) == 4 else f'{len(seeds)}-seed only: {n}/{len(seeds)}'
    return n, len(seeds), pct, ' '.join(det), verdict

def table(R, vars_, names, w=9):
    p(f'{"variant":{w}}' + ''.join(f'{PN[x]:>22}' for x in PERS))
    for v in vars_:
        row = f'{names.get(v, v):{w}}'
        for q in PERS:
            g = R[(R['var'] == v) & (R.per == q)]
            row += f'  {g.sol_day.mean():+.3f} {g.dd.mean():+.2f}/{g.dd.min():+.2f}' if len(g) else f'{"-":>22}'
        p(row)
def table2(R, vars_, names, w=9):
    p(f'{"variant":{w}}' + ''.join(f'{PN[x]:>17}' for x in PERS))
    for v in vars_:
        row = f'{names.get(v, v):{w}}'
        for q in PERS:
            g = R[(R['var'] == v) & (R.per == q)]
            row += f'  {g.buys_day.mean():4.0f} {g.rug.mean():4.1f} {g.fac.mean():5.1f}' if len(g) else f'{"-":>17}'
        p(row)
def perseed(R, vars_, names):
    seeds = sorted(set(R.seed))
    p('max DD per seed: ' + ' / '.join(names.get(v, v) for v in vars_))
    p('seed' + ''.join(f'{PN[x]:>24}' for x in PERS))
    for k in seeds:
        row = f's{k}  '
        for q in PERS:
            vals = [R[(R['var'] == v) & (R.per == q) & (R.seed == k)].dd for v in vars_]
            row += '  ' + ' '.join(f'{x.iloc[0]:+.2f}' if len(x) else '  -  ' for x in vals).rjust(22)
        p(row)
def perday(Dl, vars_, names):
    days = sorted(d for d in Dl.day.unique() if d >= '2026-12-02')
    p('SOL per day 2-6 Dec (mean of seeds):')
    p(f'{"variant":10}' + ''.join(f'{d[5:]:>8}' for d in days) + '   total')
    for v in vars_:
        g = Dl[Dl['var'] == v].groupby('day').sol.mean().reindex(days)
        p(f'{names.get(v, v):10}' + ''.join(f'{x:+8.2f}' for x in g) + f'  {g.sum():+.2f}')
def gains(prefix, tune=True):
    fs = [f for f in glob.glob(f'{P}/cache/imp/{prefix}_s*_*.json') if '2026-10-30' <= f[-15:-5] <= '2026-11-16']
    if not fs: return None, 0
    tot = {}
    for f in fs:
        d = json.load(open(f)); s = sum(d.values())
        for a, b in d.items(): tot[a] = tot.get(a, 0) + b / s
    S = pd.Series(tot) / len(fs) * 100
    return S, len(fs)

# ---------------- V1F ----------------
fv = f'{P}/runs_v1f_{SUF}.csv'
if os.path.exists(fv):
    R = pd.read_csv(fv); Dl = pd.read_csv(f'{P}/daily_v1f_{SUF}.csv')
    vars_ = [v for v in ['BASE', 'L', 'LL', 'BASE@25', 'L@25', 'LL@25'] if v in set(R['var'])]
    NM = {'BASE': 'V1F', 'L': 'V1F+LINK', 'LL': 'V1F+LITE', 'BASE@25': 'FIX25', 'L@25': 'FIX25+LINK', 'LL@25': 'FIX25+LITE'}
    p(f'=== V1F (live rule: q98 dynamic line or fixed 0.025, tiers 0.0425x[.5,1,1,1,2], max 5 open, no pause), seeds {sorted(set(R.seed))}')
    p('SOL/day (mean of seeds) | max DD mean / worst seed'); table(R, vars_, NM, 11)
    p('PASS RULE vs V1F (dynamic line, = live):')
    for v in vars_[1:]:
        n, ns, pct, det, verd = passrule(R, v, 'BASE')
        p(f'  {NM[v]:11}: DD better TUNE+TEST on {n}/{ns} seeds ({det}), profit {(f'{pct:.0f}%' if np.isfinite(pct) else 'n/a')} -> {verd}')
    if 'BASE@25' in vars_:
        p('PASS RULE vs FIX25 (fixed 0.025 line alone):')
        for v in ['L@25', 'LL@25']:
            if v in vars_:
                n, ns, pct, det, verd = passrule(R, v, 'BASE@25')
                p(f'  {NM[v]:11}: DD better on {n}/{ns} seeds ({det}), profit {(f'{pct:.0f}%' if np.isfinite(pct) else 'n/a')} -> {verd}')
    perseed(R, vars_[:3], NM)
    if len(vars_) > 3: perseed(R, vars_[3:], NM)
    p('buys/day | rug% (ret<-40%) | factory-family% (hindsight label, to 3 Dec)'); table2(R, vars_, NM, 11)
    perday(Dl, vars_, NM)
    for var in ['L', 'LL']:
        S, n = gains(f'V_{var}')
        if S is not None:
            lk = S[[i for i in S.index if i.startswith('lk_')]].sort_values(ascending=False)
            rank = S.rank(ascending=False)
            p(f'link inputs gain share {NM[var]} (TUNE models, n={n}): all link {lk.sum():.1f}% | ' +
              ', '.join(f'{a} {b:.2f}% (#{int(rank[a])})' for a, b in lk.head(5).items()))
    p()
# ---------------- paper ----------------
fp_ = f'{P}/runs_paper_{SUF}.csv'
if os.path.exists(fp_):
    R0 = pd.read_csv(fp_); D0 = pd.read_csv(f'{P}/daily_paper_{SUF}.csv'); BEST = []
    for pause in (1, 0):
        R = R0[R0.pause == pause]; Dl = D0[D0.pause == pause]
        p(f'=== PAPER MODELS (paper1 rule: top 2% / ens top 1%, flat 0.05, max 5 open), crash pause {"ON (main)" if pause else "OFF (reference)"}')
        for m in ['copy', 'ens', 'template', 'shape', 'base']:
            vars_ = [v for v in [m, f'{m}+L', f'{m}+LL'] if v in set(R['var'])]
            if not vars_: continue
            NM = {m: m, f'{m}+L': f'{m}+LINK', f'{m}+LL': f'{m}+LITE'}
            p(f'--- {m}  seeds {sorted(set(R[R["var"] == vars_[-1]].seed))}')
            table(R, vars_, NM, 14)
            cand = []
            for v in vars_[1:]:
                n, ns, pct, det, verd = passrule(R, v, m)
                p(f'  {NM[v]:13}: DD better TUNE+TEST on {n}/{ns} seeds ({det}), profit {(f'{pct:.0f}%' if np.isfinite(pct) else 'n/a')} -> {verd}')
                cand.append((n, pct, v, ns, verd))
            if pause and cand:
                n, pct, v, ns, verd = max(cand)
                BEST.append(dict(model=m, var=v, label=NM[v], verdict=f'best link variant {NM[v]}: DD better on {n}/{ns} seeds, '
                                 f'profit {(f'{pct:.0f}%' if np.isfinite(pct) else 'n/a')} -> {verd}'))
            if pause:
                perseed(R, vars_, NM); table2(R, vars_, NM, 14); perday(Dl, vars_, NM)
                for v in vars_[1:]:
                    S, n = gains(f'P_{v}')
                    if S is not None:
                        lk = S[[i for i in S.index if i.startswith('lk_')]].sort_values(ascending=False); rank = S.rank(ascending=False)
                        p(f'  link gain share {NM[v]} (TUNE, n={n}): all link {lk.sum():.1f}% | ' +
                          ', '.join(f'{a} {b:.2f}% (#{int(rank[a])})' for a, b in lk.head(4).items()))
            p()
if os.path.exists(fp_) and BEST: pd.DataFrame(BEST).to_csv(f'{P}/best_{SUF}.csv', index=False)
txt = '\n'.join(out); open(f'{P}/report_{SUF}.txt', 'w').write(txt + '\n'); print(txt)
