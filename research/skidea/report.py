"""Compact Discord-style report from runs_<TAG>.csv / daily_<TAG>.csv (eval.py). Baseline = V1F|f0.2 (live now).
Sorted by mean max DD (less negative first), then SOL/day.   python report.py TAG
"""
import sys, numpy as np, pandas as pd
H = '/root/aiden-bot/research/skidea'; TAG = sys.argv[1]; BL = 'V1F|f0.2'
G = pd.read_csv(f'{H}/runs_{TAG}.csv'); D = pd.read_csv(f'{H}/daily_{TAG}.csv')
out = []
lab = {'TUNE': 'TUNE 30 Oct-16 Nov (clean)', 'TEST': 'TEST 17-25 Nov (clean)', 'NEW': 'NEW 26 Nov-1 Dec',
       'D2': '2 Dec 00:00-17:30 (NOT clean: the fix was designed after seeing today)'}
passes = {}
for per in ['TUNE', 'TEST', 'NEW', 'D2']:
    g = G[G.per == per]; b = g[g['var'] == BL].set_index('seed')
    rows = []
    for v, x in g.groupby('var'):
        x = x.set_index('seed'); com = x.index.intersection(b.index)
        better = int((x.dd[com] > b.dd[com] + 1e-12).sum())
        prof = x.sol_day[com].mean() / b.sol_day[com].mean() * 100 if len(com) else np.nan
        rows.append((v, x.sol_day.mean(), x.dd.mean(), x.dd.min(), better, len(com), prof, x.buys_day.mean(), x.rug.mean(), x.top_rug.mean()))
        if per in ('TUNE', 'TEST'): passes.setdefault(v, []).append((better, len(com), prof))
    rows.sort(key=lambda r: (-r[2], -r[1]))
    out.append(lab[per])
    out.append(f"{'variant':14s} SOL/d  DD mean/worst  better  profit  buys/d  rug%  2x-rug%")
    for v, s, dm, dw, bt, n, pf, bu, rg, tr in rows:
        out.append(f"{v:14s} {s:+.2f}  {dm:+.2f}/{dw:+.2f}   {'-' if v == BL else f'{bt}/{n}':5s}  {pf:4.0f}%   {bu:4.0f}  {rg:4.1f}  {tr:5.1f}")
    out.append('')
out.append('PASS rule (better DD than V1F|f0.2 in TUNE and TEST on >= 3/4 seeds (all seeds if fewer), profit >= 90% in both):')
for v, l in sorted(passes.items()):
    if v == BL: continue
    ok = all(bt >= (3 if n == 4 else n) and pf >= 90 for bt, n, pf in l)
    out.append(f"  {v:14s} {'PASS' if ok else 'fail'}  " + '  '.join(f'{bt}/{n} {pf:.0f}%' for bt, n, pf in l))
out.append('')
d = D[D.day >= '2026-11-26'].groupby(['var', 'day']).agg(sol=('sol', 'mean'), tr=('top_rug', 'mean')).reset_index()
P = d.pivot(index='day', columns='var', values='sol'); T = d.pivot(index='day', columns='var', values='tr')
vs = [BL] + [v for v in P.columns if v != BL]
out.append('per day SOL (mean of seeds), 26 Nov-2 Dec:')
out.append('day   ' + ' '.join(f'{v[:11]:>11s}' for v in vs))
for day, r in P.iterrows(): out.append(f'{day[5:]} ' + ' '.join(f'{r[v]:+11.2f}' for v in vs))
out.append('per day rug% of 2x buys:')
for day, r in T.iterrows(): out.append(f'{day[5:]} ' + ' '.join(f'{r[v]:11.0f}' for v in vs))
open(f'{H}/report_{TAG}.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
