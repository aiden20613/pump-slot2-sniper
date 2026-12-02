"""Tables for report.txt + the TUNE-only choices.
    python report.py select   -> select.txt + retrain3.json: TUNE ranking of every exit on the FIXED picks per option and
                                 the 3 best non-SOL-specific exits to retrain
    python report.py final    -> report.txt + choice.json (TUNE-chosen exit / option, used by plot.py)
Choice rule (TUNE 10-30..11-16 only): candidates must make money on TUNE (seed-mean SOL/day at 0.05 > 0); then the best
(least negative) seed-mean max DD, rounded to 0.01 SOL; ties -> higher SOL/day.
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/nonsol-exits')
from sim import LABEL, EXITS2, RULES
R = '/root/aiden-bot/research/nonsol-exits'
G = pd.read_csv(f'{R}/grid.csv')
OPTS = [(v, q) for v in ('B', 'C') for q in ('q98', 'q99', 'q99.8')]
NONSOL = [r for r in RULES if r not in EXITS2]

def g(src, rule, v, q, per):
    x = G[(G.src == src) & (G.rule == rule) & (G.variant == v) & (G.q == q) & (G.period == per)]
    return x.iloc[0] if len(x) else None

def rank_tune(src, rules, v, q):
    c = []
    for r in rules:
        x = g(src if not (src == 'retrained' and r == 'tp30_sl20_120') else 'fixed', r, v, q, 'TUNE')
        if x is None: continue
        c.append((r, x.sol05_day, x.dd05))
    ok = sorted([t for t in c if t[1] > 0], key=lambda t: (-round(t[2], 2), -t[1]))
    return ok + sorted([t for t in c if t[1] <= 0], key=lambda t: -t[1])

def hdr():
    return (f"{'exit':22s} | {'TUNE/d':>7s} {'DD':>5s} {'wDD':>5s} {'%/b':>5s} | {'TEST/d':>7s} {'DD':>5s} {'wDD':>5s} {'wDay':>6s} {'b/d':>4s} "
            f"{'%/b':>5s} {'win':>3s} {'aWin':>4s} {'aLos':>4s} {'cr%':>4s} {'hold':>4s} {'ce%':>4s} | {'EXT/d':>7s} {'DD':>5s} | {'T+E/d':>7s} {'DD':>5s}")
def row(lab, x):
    t, s, e, te = (x.get(k) for k in ('TUNE', 'TEST', 'EXT', 'TEST+EXT'))
    f = lambda v, fmt: format(v, fmt) if v is not None and not (isinstance(v, float) and np.isnan(v)) else 'nan'
    return (f"{lab:22s} | {t.sol05_day:+7.3f} {t.dd05:+5.2f} {t.dd05_worst:+5.2f} {t.pct_buy:+5.1f} | {s.sol05_day:+7.3f} {s.dd05:+5.2f} {s.dd05_worst:+5.2f} "
            f"{s.worst05:+6.3f} {s.buys_day:4.0f} {s.pct_buy:+5.1f} {s.win*100:3.0f} {f(s.avg_win*100, '+4.0f')} {f(s.avg_loss*100, '+4.0f')} "
            f"{s.crash_share*100:4.1f} {s.hold:4.0f} {s.ce_share*100:4.1f} | {e.sol05_day:+7.3f} {e.dd05:+5.2f} | {te.sol05_day:+7.3f} {te.dd05:+5.2f}")
def get4(src, rule, v, q):
    if src == 'retrained' and rule == 'tp30_sl20_120': src = 'fixed'
    d = {p: g(src, rule, v, q, p) for p in ('TUNE', 'TEST', 'EXT', 'TEST+EXT')}
    return d if all(x is not None for x in d.values()) else None

mode = sys.argv[1]
out = []
if mode == 'select':
    out.append('FIXED PICKS (current B/C models, not retrained): every exit simulated on the same picks. Seed mean '
               f"({int(G[G.src == 'fixed'].seeds.max())} seeds); DD/wDD = mean / worst seed max drawdown at 0.05 SOL; TUNE 10-30..11-16, TEST 11-17..11-24, EXT 11-25..11-29.")
    ranks = {}
    for v, q in OPTS:
        out.append(f'\n== {v} {q} (fixed picks)'); out.append(hdr())
        rk = rank_tune('fixed', list(RULES), v, q)
        for i, (r, _, _) in enumerate(rk):
            x = get4('fixed', r, v, q)
            out.append(row(f'{i+1:2d} {LABEL[r]}', x))
            ranks.setdefault(r, []).append(i + 1)
    avg = sorted(((np.mean(ranks[r]), r) for r in NONSOL), key=lambda t: t[0])
    out.append('\nTUNE rank (DD-first rule) of the non-SOL-specific exits, mean over the 6 options: ' +
               ', '.join(f'{LABEL[r]} {m:.1f}' for m, r in avg))
    top3 = [r for _, r in avg[:3]]
    out.append('-> retrain the 5 exits2 rules + ' + ', '.join(LABEL[r] for r in top3))
    json.dump({'retrain3': top3}, open(f'{R}/retrain3.json', 'w'))
    txt = '\n'.join(out); print(txt); open(f'{R}/select.txt', 'w').write(txt + '\n'); sys.exit()

# ---- final
top3 = json.load(open(f'{R}/retrain3.json'))['retrain3']
RET = ['tp30_sl20_120'] + [r for r in EXITS2 if r != 'tp30_sl20_120'] + top3
seeds_r = G[G.src == 'retrained'].groupby('rule').seeds.max().to_dict()
out.append('RETRAINED: B/C walk-forward retrained on each exit\'s own ret (y = clip(ret_rule)); \'old picks\' = the same exit on the current '
           'model\'s picks. Seeds per retrained rule: ' + ', '.join(f'{LABEL[r]} {int(n)}' for r, n in seeds_r.items()))
cand = []
for v, q in OPTS:
    out.append(f'\n== {v} {q}'); out.append(hdr())
    rk = rank_tune('retrained', RET, v, q)
    for i, (r, _, _) in enumerate(rk):
        x = get4('retrained', r, v, q)
        if x is None: continue
        out.append(row(f'{i+1:2d} {LABEL[r]}' + (' retr' if r != 'tp30_sl20_120' else ''), x))
        if r != 'tp30_sl20_120':
            y = get4('fixed', r, v, q)
            out.append(row('     old picks', y))
    if rk:
        r0, s0, d0 = rk[0]
        out.append(f'TUNE choice for {v} {q}: {LABEL[r0]} (TUNE {s0:+.3f}/day DD {d0:+.2f})')
        cand.append(dict(variant=v, q=q, rule=r0, src='retrained' if r0 != 'tp30_sl20_120' else 'fixed', tune_sol=s0, tune_dd=d0))
# overall: across options and their TUNE-chosen exits, same rule (money on TUNE, then DD, then SOL/day)
ok = [c for c in cand if c['tune_sol'] > 0]
best = sorted(ok, key=lambda c: (-round(c['tune_dd'], 2), -c['tune_sol']))[0]
out.append(f"\nOVERALL TUNE CHOICE (same rule across the 6 options): {best['variant']} {best['q']} with {LABEL[best['rule']]} ({best['src']})")
json.dump({'chosen': best, 'cands': cand, 'plot_options': [(best['variant'], best['q'])] + [o for o in (('C', 'q98'), ('B', 'q98')) if o != (best['variant'], best['q'])][:1],
           'plot_rules': [r for r in dict.fromkeys([best['rule'] if best['rule'] != 'tp30_sl20_120' else top3[0], 'tp30_sl20_300', 'tp100_sl60_120'] + top3[:1])][:3]},
          open(f'{R}/choice.json', 'w'), indent=1)

# ---- details for the chosen option + the current exit on the same option
v, q, cr, cs = best['variant'], best['q'], best['rule'], best['src']
GR = pd.read_csv(f'{R}/grid_runs.csv')
def gs(src, rule, per):
    if rule == 'tp30_sl20_120': src = 'fixed'
    return g(src, rule, v, q, per)
out.append(f'\n== CHOSEN {v} {q} {LABEL[cr]} ({cs}) vs now (+30/-20/2m) on the same option, seed mean (min..max seed)')
out.append(f"{'period':9s} | {'chosen: b/d':>11s} {'%/buy':>6s} {'SOL/d':>7s} {'(seeds)':>17s} {'DD':>5s} {'wDD':>5s} {'win%':>4s} | {'now: b/d':>8s} {'%/buy':>6s} {'SOL/d':>7s} {'DD':>5s}")
for per in ['TUNE', 'TEST', 'EXT', 'TEST+EXT'] + [d[5:] for d in pd.date_range('2026-11-17', '2026-11-29').strftime('%Y-%m-%d')]:
    a, b = gs(cs, cr, per), gs('fixed', 'tp30_sl20_120', per)
    if a is None or b is None: continue
    out.append(f"{per:9s} | {a.buys_day:11.1f} {a.pct_buy:+6.2f} {a.sol05_day:+7.3f} ({a.sol05_min:+.3f}..{a.sol05_max:+.3f}) {a.dd05:+5.2f} {a.dd05_worst:+5.2f} {a.win*100:4.0f} | "
               f"{b.buys_day:8.1f} {b.pct_buy:+6.2f} {b.sol05_day:+7.3f} {b.dd05:+5.2f}")
out.append('\nSwap-cost scenarios at 0.05 (SOL/day): swap 0 | -0.0005 SOL per trade | 0.5% per leg; and at 0.1 SOL (swap 0)')
for lab, src, rule in (('chosen', cs, cr), ('now', 'fixed', 'tp30_sl20_120')):
    for per in ('TUNE', 'TEST', 'EXT', 'TEST+EXT'):
        a = gs(src, rule, per)
        out.append(f'  {lab:6s} {per:8s}: {a.sol05_day:+.4f} | {a.sol05_fix_day:+.4f} | {a.sol05_stress_day:+.4f} | @0.1 {a.sol10_day:+.4f}; '
                   f'curve-completed exits {a.ce_share*100:.1f}% of buys, P&L share {a.ce_pnl_share*100 if a.ce_pnl_share == a.ce_pnl_share else float("nan"):.0f}%; '
                   f'crash {a.crash_share*100:.1f}%, hold {a.hold:.0f}s, avg win {a.avg_win*100:+.1f}% / loss {a.avg_loss*100:+.1f}%, worst day {a.worst05:+.3f} (worst seed-day {a.worst05_min:+.3f})')
QA = pd.read_csv(f'{R}/qgroup.csv')
out.append(f'\nPer quote group, chosen {v} {q} {LABEL[cr]} ({cs}) | now on the same option: buys/day, %/buy, SOL/day@0.05, DD')
for per in ('TUNE', 'TEST', 'EXT'):
    a = QA[(QA.src == cs) & (QA.rule == cr) & (QA.variant == v) & (QA.q == q) & (QA.period == per)].set_index('qgroup')
    b = QA[(QA.src == 'fixed') & (QA.rule == 'tp30_sl20_120') & (QA.variant == v) & (QA.q == q) & (QA.period == per)].set_index('qgroup')
    out.append(f'  {per}: ' + ' | '.join(f'{k} {a.loc[k].buys_day:.1f}/d {a.loc[k].pct_buy:+.1f}% {a.loc[k].sol05_day:+.4f} DD {a.loc[k].dd05:+.2f}'
                                         + (f' (now {b.loc[k].pct_buy:+.1f}% {b.loc[k].sol05_day:+.4f})' if k in b.index else '') for k in a.sort_values('buys_day', ascending=False).index))
SF = pd.read_csv(f'{R}/sol_f1.csv').set_index('period')
out.append('\nSOL F1 q98 (live SOL bot rule, +30/-20/2m, pipeline tables, seeds mean): ' + '; '.join(
    f'{p} {SF.loc[p].buys_day:.0f} b/d {SF.loc[p].pct_buy:+.2f}%/buy {SF.loc[p].sol05_day:+.3f} SOL/d DD {SF.loc[p].dd05:+.2f}' for p in ('TUNE', 'TEST', 'EXT', 'TEST+EXT')))
out.append('  per day: ' + ', '.join(f'{d[5:]} {SF.loc[d[5:]].sol05_day:+.3f}' for d in pd.date_range('2026-11-17', '2026-11-29').strftime('%Y-%m-%d')))
SH = G[G.src == 'shuffled']
if len(SH):
    out.append('\nLEAK GATE (y shuffled within day, seed 22): ' + '; '.join(
        f'{r.variant} {r.q} {LABEL[r.rule]} {r.period}: {r.pct_buy:+.2f}%/buy {r.sol05_day:+.3f} SOL/d' for _, r in SH[SH.period.isin(['TUNE', 'TEST+EXT'])].iterrows()))
# single-seed standouts: TEST+EXT seed-mean > 0 but < half the seeds > 0, or the seed range > 2x |mean|
fl = []
for (src, rule, vv, qq), x in GR[GR.period == 'TEST+EXT'].groupby(['src', 'rule', 'variant', 'q']):
    m = x.sol05_day.mean()
    if len(x) > 1 and m > 0 and ((x.sol05_day > 0).sum() * 2 < len(x) or (x.sol05_day.max() - x.sol05_day.min()) > 2 * abs(m)):
        fl.append(f'{src} {vv} {qq} {LABEL[rule]} (mean {m:+.4f}, seeds ' + ', '.join(f'{z:+.3f}' for z in x.sol05_day) + ')')
out.append('\nSeed-unstable positives on TEST+EXT (flag): ' + ('; '.join(fl) if fl else 'none'))
txt = '\n'.join(out); print(txt); open(f'{R}/report_tables.txt', 'w').write(txt + '\n')
