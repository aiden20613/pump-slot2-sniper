"""STACK_FP parity: which F1 picks get a 2nd buy, aiden-live's code (target-stack f1-replay, replay-D.jsonl) vs
(1) the backtest/research rule of research/stackfp/eval.py (F1 seed-1 scores, fp = rugwave 'base' seed 1 s >= its cut,
    factory veto busy_full seed 1 P >= 0.3) on days it has (28-29 Nov), and
(2) the live bot's own decision log (data-live/decisions.jsonl: fp_score / fp_cut_q98 / fac_p on its F1 picks) and the paper
    bot's fp picks (data/trades.jsonl + paused.jsonl) on every day.
Read-only. usage: compare.py DAY... -> prints per day + writes compare.txt"""
import json, os, sys, numpy as np, pandas as pd
R = '/root/aiden-bot/research'; P = f'{R}/stackfp/parity'
days = sys.argv[1:] or ['2026-11-28', '2026-11-29', '2026-11-30', '2026-12-01']
DET = pd.concat([pd.read_parquet(f'{R}/stackfp/cache/det/{f}.parquet') for f in ('busy_full_s1', 'busy_full_s1_live')
                 if os.path.exists(f'{R}/stackfp/cache/det/{f}.parquet')]).drop_duplicates('mint', keep='last').set_index('mint').p
LD = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if d.get('model') == 'f1' and d.get('fp_score') is not None:
        LD[d['mint']] = d
paper_fp = set()
for f in ('trades', 'paused'):
    for l in open(f'/root/aiden-bot/data/{f}.jsonl'):
        t = json.loads(l)
        if t.get('model') == 'fp' and not t.get('gap'):
            paper_fp.add(t['mint'])
out = []
def say(s=''):
    print(s); out.append(s)

def research(day):
    f1f = f'{R}/rugwave/scores/F1_s1_{day}.parquet' if day <= '2026-11-25' else f'{R}/exits3/cache/scores/STORED_s1_{day}.parquet'
    bf = f'{R}/stackfp/cache/scores/base_s1_{day}.parquet'
    if not (os.path.exists(f1f) and os.path.exists(bf)):
        return None
    F = pd.read_parquet(f1f).drop_duplicates('mint').set_index('mint'); B = pd.read_parquet(bf).drop_duplicates('mint').set_index('mint')
    Y = F[F.s >= F.cut].copy()
    b = B.reindex(Y.index); Y['fp'] = (b.s >= b.cut).to_numpy(); Y['fps'] = b.s.to_numpy(); Y['fpc'] = b.cut.to_numpy()
    Y['p'] = np.nan_to_num(DET.reindex(Y.index).to_numpy(), nan=0.0)
    Y['st2'] = Y.fp & (Y.p < 0.3)
    return Y

for day in days:
    f = f'{P}/replay-{day}.jsonl'
    if not os.path.exists(f):
        say(f'{day}: no replay'); continue
    t0, t1 = pd.Timestamp(day, tz='UTC').timestamp(), pd.Timestamp(day, tz='UTC').timestamp() + 86400
    rows = [json.loads(l) for l in open(f)]
    X = pd.DataFrame([dict(mint=r['mint'], t0=r['t0'], s=r['score'], cut=r['cut'], fps=r['fp_score'], fpc=r['fp_cut'], fp=r['fp_pick'],
                           p=(r.get('fac') or {}).get('p') if isinstance(r.get('fac'), dict) else None) for r in rows])
    X = X[(X.t0 >= t0) & (X.t0 < t1)].drop_duplicates('mint').set_index('mint')
    pick = X[X.s >= X.cut].copy()
    pick['veto'] = pick.p.fillna(0) >= 0.3
    pick['st2'] = pick.fp & ~pick.veto
    say(f'== {day} (code: target-stack f1-replay) F1 picks {len(pick)}, factory vetoes {int(pick.veto.sum())}, bought {int((~pick.veto).sum())}, '
        f'fp agrees on {int(pick.fp.sum())} picks, 2nd buys (fp & not vetoed) {int(pick.st2.sum())}; fp cut {X.fpc.iloc[0]:.6f}, '
        f'no fp score {int(pick.fps.isna().sum())}')
    # the code's own rule recomputed from its logged numbers (fp_pick == fp_score >= fp_cut)
    rec = (pick.fps >= pick.fpc)
    say(f'   fp_pick == (fp_score >= fp_cut) on {int((rec == pick.fp).sum())}/{len(pick)}')
    Y = research(day)
    if Y is not None:
        u = pick.index.union(Y.index)
        inA, inB = u.isin(pick.index), u.isin(Y.index)
        com = pick.index.intersection(Y.index)
        a, b = pick.loc[com], Y.loc[com]
        dfp = np.abs(a.fps - b.fps)
        say(f'   vs research/backtest rule: F1 picks code {len(pick)} / research {len(Y)} / both {len(com)}; '
            f'fp score |diff| max {dfp.max():.2e} (cut code {a.fpc.iloc[0]:.6f} research {b.fpc.iloc[0]:.6f}); '
            f'fp agree same {int((a.fp == b.fp).sum())}/{len(com)}; factory veto same {int(((a.p.fillna(0) >= .3) == (b.p >= .3)).sum())}/{len(com)}; '
            f'2nd buy same {int((a.st2 == b.st2).sum())}/{len(com)}')
        sa, sb = set(pick.index[pick.st2]), set(Y.index[Y.st2])
        say(f'   2nd-buy coins: code {len(sa)}, research {len(sb)}, both {len(sa & sb)}, code only {len(sa - sb)}, research only {len(sb - sa)}')
        for m in sorted((sa ^ sb))[:12]:
            ra = pick.loc[m] if m in pick.index else None; rb = Y.loc[m] if m in Y.index else None
            why = []
            if ra is None: why.append('not an F1 pick in the code (F1 score %.4f vs research %.4f, cut %.4f)' % (X.s.get(m, np.nan), rb.s, rb.cut))
            elif rb is None: why.append('not an F1 pick in research')
            else:
                if ra.fp != rb.fp: why.append(f'fp {ra.fps:.5f}/{ra.fpc:.5f} vs research {rb.fps:.5f}/{rb.fpc:.5f}')
                if (ra.p or 0) >= .3 != (rb.p >= .3): why.append(f'factory P code {ra.p} vs research {rb.p:.3f}')
                if not why: why.append(f'factory P code {ra.p} vs research {rb.p:.3f}')
            say(f'     {m[:12]}… {"code" if m in sa else "research"} only: ' + '; '.join(why))
    # vs the live bot's own log on that day's F1 picks
    L = {m: d for m, d in LD.items() if t0 <= d.get('t0', 0) < t1}
    lp = {m for m, d in L.items() if d.get('score') is not None and d.get('cut') is not None and d['score'] >= d['cut']}
    com = sorted(lp & set(pick.index))
    if com:
        lfp = np.array([L[m]['fp_score'] for m in com]); lfc = np.array([L[m]['fp_cut_q98'] for m in com])
        same_fp = int(((lfp >= lfc) == pick.loc[com].fp.to_numpy()).sum())
        dmax = float(np.max(np.abs(lfp - pick.loc[com].fps.to_numpy())))
        fl = [(m, L[m].get('fac_p')) for m in com if L[m].get('fac_p') is not None]
        fv = sum((p >= .3) == (pick.loc[m].p >= .3) for m, p in fl if pick.loc[m].p is not None)
        stl = {m for m in com if L[m]['fp_score'] >= L[m]['fp_cut_q98'] and (L[m].get('fac_p') if L[m].get('fac_p') is not None else (pick.loc[m].p or 0)) < .3}
        say(f'   vs live decisions.jsonl: live F1 picks {len(lp)} (logged), both {len(com)}; fp score |diff| max {dmax:.2e}, '
            f'live cut {lfc[0]:.6f}; fp agree same {same_fp}/{len(com)}; live fac_p logged on {len(fl)}, veto same {fv}/{len(fl)}; '
            f'2nd buy same {sum((m in stl) == bool(pick.loc[m].st2) for m in com)}/{len(com)}')
        pf = sum((m in paper_fp) == bool(pick.loc[m].fp) for m in com)
        say(f'   vs paper bot fp picks (trades + paused): fp agree same {pf}/{len(com)}')
        miss = sorted(lp - set(pick.index))[:5]
        if lp - set(pick.index) or set(pick.index) - lp:
            say(f'   F1 pick sets differ: live only {len(lp - set(pick.index))}, code replay only {len(set(pick.index) - lp)} (live outages / restarts / model reloads)')
open(f'{P}/compare.txt', 'w').write('\n'.join(out) + '\n')
