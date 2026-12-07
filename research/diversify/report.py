"""Summaries from eval.py output. env TAG.  -> report_<TAG>.txt, choice_<TAG>.csv
Size choice (no look-ahead): per candidate and main mode, the largest grid size whose WORST-seed combined TUNE max DD
<= 1.25 x V1F's worst-seed TUNE max DD. Pass rule: combined SOL/|DD| > V1F alone in TUNE and TEST on >= 3/4 seeds
(>= all seeds if fewer than 4) AND candidate alone SOL/day > 0 in TUNE and TEST (mean of seeds).
"""
import os, numpy as np, pandas as pd
DV = '/root/aiden-bot/research/diversify'; TAG = os.environ.get('TAG', 's1')
MN = pd.read_csv(f'{DV}/main_{TAG}.csv'); P = pd.read_csv(f'{DV}/pairs_{TAG}.csv')
PERS = ['TUNE', 'TEST', 'NEW', 'D2']
NAME = {'V4t': 'C1 V4t rug-punished x2 target, top2%', 'V4w': 'C1 V4w rug-weight 3, top2%', 'ens': 'C3 ens top1%',
        'base': 'C3 fp/base top2%', 'FT_fix0.025': 'C2 first-time, V1F>=0.025', 'FT_fix0.02': 'C2 first-time, V1F>=0.020',
        'FT_fix0.015': 'C2 first-time, V1F>=0.015', 'FT_q98': "C2 first-time, >=yday FT q98", 'FT_q95': "C2 first-time, >=yday FT q95",
        'FT_q90': "C2 first-time, >=yday FT q90", 'NIGHT': 'C4 V1F night 04-12 UTC (ref)', 'X50': 'C5 +50/-30/5m retrained (ref)'}
out = []
def w(s=''): out.append(s)
nseed = MN.seed.nunique(); need = 3 if nseed >= 4 else nseed
choice = []
for mode in ('FIX', 'DYN'):
    m = MN[MN.cand == f'V1F_{mode}']
    mt = m[m.per == 'TUNE']; lim = 1.25 * mt.dd.min()
    w(f'===== MAIN V1F_{mode}  ({"fixed line 0.025" if mode == "FIX" else "yesterday q98"}), size 0.06375 tiers, {nseed} seed(s) =====')
    w('period  SOL/day  maxDD mean/worst  buys/day  rug%  %/buy  SOL/|DD|')
    for per in PERS:
        g = m[m.per == per]
        w(f'{per:5s}  {g.sol_day.mean():+.3f}  {g.dd.mean():+.3f}/{g.dd.min():+.3f}  {g.buys_day.mean():5.0f}  {g.rug.mean():4.1f}  {g.pct.mean():+.2f}  {(g.sol_day / -g.dd).mean():.2f}')
    w(f'size rule: combined worst-seed TUNE DD <= 1.25 x {mt.dd.min():.3f} = {lim:.3f}')
    Pm = P[P.main == mode]
    for c, G in Pm.groupby('cand'):
        T = G[G.per == 'TUNE'].groupby('size').comb_dd.min()
        ok = T[T >= lim]
        sb = float(ok.index.max()) if len(ok) else float(T.index.min())
        S = G[np.isclose(G['size'], sb)]; SR = G[np.isclose(G['size'], 0.065)]
        r = dict(main=mode, cand=c, size=sb, fits=len(ok) > 0)
        for per in PERS:
            g = SR[SR.per == per]
            if len(g): r.update({f'{per}_r_sol': g.c_sol.mean(), f'{per}_r_dd': g.c_dd.mean(), f'{per}_r_ddw': g.c_dd.min(),
                                 f'{per}_r_pos': int((g.c_sol > 0).sum())})
        for per in PERS + ['ALL']:
            g = S[S.per == per]
            if not len(g): continue
            mm = m[m.per == per].set_index('seed')
            gi = g.set_index('seed')
            better = ((gi.comb_sol / -gi.comb_dd) > (mm.sol_day / -mm.dd).reindex(gi.index)).sum()
            r.update({f'{per}_c_sol': g.c_sol.mean(), f'{per}_c_dd': g.c_dd.mean(), f'{per}_c_ddw': g.c_dd.min(), f'{per}_c_buys': g.c_buys.mean(),
                      f'{per}_c_rug': g.c_rug.mean(), f'{per}_c_pct': g.c_pct.mean(), f'{per}_comb_sol': g.comb_sol.mean(),
                      f'{per}_comb_dd': g.comb_dd.mean(), f'{per}_comb_ddw': g.comb_dd.min(), f'{per}_ov': g.overlap.mean(),
                      f'{per}_rugov': g.rug_ov.mean(), f'{per}_corr': g['corr'].mean(), f'{per}_better': int(better), f'{per}_n': len(g),
                      f'{per}_main_sol': mm.sol_day.mean(), f'{per}_main_dd': mm.dd.mean(), f'{per}_lossd': g.main_lossdays.mean(),
                      f'{per}_saved': g.cand_won_on_main_loss.mean(), f'{per}_c_sol_pos': int((g.c_sol > 0).sum()),
                      f'{per}_main_ddw': mm.dd.min()})
        r['pass'] = bool(r['fits'] and r.get('TUNE_better', 0) >= need and r.get('TEST_better', 0) >= need
                         and r.get('TUNE_r_sol', -1) > 0 and r.get('TEST_r_sol', -1) > 0)
        choice.append(r)
C = pd.DataFrame(choice); C.to_csv(f'{DV}/choice_{TAG}.csv', index=False)
for mode in ('FIX', 'DYN'):
    K = C[C.main == mode].copy()
    w(f'\n===== CANDIDATES ALONE at the SAME flat size 0.065 (comparable)  main={mode} =====')
    w('cand          | TUNE sol/day dd(mean/worst) +seeds | TEST sol/day dd +seeds | NEW sol dd | D2 sol dd | buys/day T/T rug% T/T %/buy@chosen')
    for _, r in K.sort_values('TEST_r_dd', ascending=False).iterrows():
        s = f"{r.cand:12s} |"
        for per in ('TUNE', 'TEST'):
            s += f" {r[f'{per}_r_sol']:+.3f} {r[f'{per}_r_dd']:+.3f}/{r[f'{per}_r_ddw']:+.3f} {int(r[f'{per}_r_pos'])}/4 |"
        for per in ('NEW', 'D2'):
            s += f" {r[f'{per}_r_sol']:+.3f} {r[f'{per}_r_dd']:+.3f} |" if pd.notna(r.get(f'{per}_r_sol')) else '   n/a        |'
        s += f" {r.TUNE_c_buys:3.0f}/{r.TEST_c_buys:3.0f} {r.TUNE_c_rug:4.1f}/{r.TEST_c_rug:4.1f}"
        w(s)
    w(f'\n===== CANDIDATES ALONE (own wallet, flat size chosen by the DD rule)  main={mode} =====')
    w('cand          size  | TUNE sol/day dd(mean/worst) buys rug% %/buy | TEST sol/day dd buys rug% %/buy | NEW sol dd | D2 sol dd')
    for _, r in K.sort_values('TEST_c_dd', ascending=False).iterrows():
        s = f"{r.cand:12s} {r['size']:.3f} |"
        for per in ('TUNE', 'TEST'):
            s += f" {r[f'{per}_c_sol']:+.3f} {r[f'{per}_c_dd']:+.3f}/{r[f'{per}_c_ddw']:+.3f} {r[f'{per}_c_buys']:4.0f} {r[f'{per}_c_rug']:4.1f} {r[f'{per}_c_pct']:+5.2f} |"
        for per in ('NEW', 'D2'):
            s += f" {r.get(f'{per}_c_sol', np.nan):+.3f} {r.get(f'{per}_c_dd', np.nan):+.3f} |" if f'{per}_c_sol' in r and pd.notna(r.get(f'{per}_c_sol')) else '   n/a        |'
        w(s)
    w(f'\n===== PAIRS V1F_{mode} + candidate (separate wallets) - sorted by TEST combined DD (mean), then profit =====')
    w('cand          size  ovl% rugovl% corr | TUNE comb sol dd(mean/worst) seeds-better | TEST comb sol dd seeds-better | NEW comb sol dd | D2 comb sol dd | PASS')
    m = MN[MN.cand == f'V1F_{mode}']
    s = 'V1F alone    0.064                  |'
    for per in ('TUNE', 'TEST'):
        g = m[m.per == per]; s += f' {g.sol_day.mean():+.3f} {g.dd.mean():+.3f}/{g.dd.min():+.3f}        |'
    for per in ('NEW', 'D2'):
        g = m[m.per == per]; s += f' {g.sol_day.mean():+.3f} {g.dd.mean():+.3f} |'
    w(s)
    for _, r in K.sort_values(['TEST_comb_dd', 'TEST_comb_sol'], ascending=[False, False]).iterrows():
        s = f"{r.cand:12s} {r['size']:.3f} {r.ALL_ov:4.0f} {r.ALL_rugov:5.0f}  {r.ALL_corr:+.2f} |" if pd.notna(r.get('ALL_ov')) else f"{r.cand:12s} {r['size']:.3f} {r.TUNE_ov:4.0f} {r.TUNE_rugov:5.0f}  {r.TUNE_corr:+.2f} |"
        for per in ('TUNE', 'TEST'):
            s += f" {r[f'{per}_comb_sol']:+.3f} {r[f'{per}_comb_dd']:+.3f}/{r[f'{per}_comb_ddw']:+.3f} {int(r[f'{per}_better'])}/{int(r[f'{per}_n'])} |"
        for per in ('NEW', 'D2'):
            s += f" {r[f'{per}_comb_sol']:+.3f} {r[f'{per}_comb_dd']:+.3f} |" if pd.notna(r.get(f'{per}_comb_sol')) else '   n/a        |'
        s += (' PASS' if r['pass'] else ' fail') + ('' if r['fits'] else ' (no size fits DD rule)')
        w(s)
    w('days V1F lost (ALL) / of those the candidate won: ' + ', '.join(f"{r.cand} {r.ALL_lossd:.0f}/{r.ALL_saved:.1f}" for _, r in K.iterrows() if pd.notna(r.get('ALL_lossd'))))
open(f'{DV}/report_{TAG}.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
