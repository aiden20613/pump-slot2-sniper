"""Tables from eval runs (purple on): per period mean over seeds, worst seed DD; ranked by mean DD then SOL/day.  python report.py TAG"""
import sys, pandas as pd, numpy as np
R = '/root/aiden-bot/research/fastrug'
TAG = sys.argv[1]
G = pd.read_csv(f'{R}/runs_{TAG}.csv'); G = G[G.purple]
NAMES = {'OFF': 'no filter (OFF)', 'OLD_N_none': 'factory NIGHTLY (as live)', 'OLD_H_none': 'factory HOURLY', 'GEN_H_hl24': 'any-rug HOURLY hl24h'}
def nice(r):
    if r == 'OFF': return NAMES['OFF']
    v, t = r.rsplit(' ', 1); return f'{NAMES.get(v, v)} {t}'
out = []
for per in G.per.unique():
    g = G[G.per == per]; off = g[g.rule == 'OFF'].set_index('seed')
    rows = []
    for rn, x in g.groupby('rule'):
        x = x.set_index('seed')
        rows.append(dict(rule=nice(rn), sol=x.sol.mean(), dd=x.dd.mean(), ddw=x.dd.min(), better=int((x.dd > off.dd.reindex(x.index) + 1e-9).sum()), ns=len(x),
                         rug=x.rug.mean(), skip=x.skip.mean(), skr=x.sk_rug.mean(), skw=x.sk_win.mean(), buys=x.n.mean()))
    T = pd.DataFrame(rows).sort_values(['dd', 'sol'], ascending=[False, False])
    out.append(f'\n== {per}  (SIMULATED live rule with purple, mean of {T.ns.max()} seeds; ranked by max DD)')
    out.append(f"{'rule':30s} {'SOL/day':>7s} {'maxDD':>6s} {'worst':>6s} {'DD<OFF':>6s} {'buys/d':>6s} {'rug%':>5s} {'skip%':>5s} {'skRug/d':>7s} {'skWin/d':>7s}")
    for r in T.itertuples():
        out.append(f"{r.rule:30s} {r.sol:+7.3f} {r.dd:+6.2f} {r.ddw:+6.2f} {r.better:4d}/{r.ns} {r.buys:6.1f} {r.rug:5.1f} {r.skip:5.1f} {r.skr:7.1f} {r.skw:7.1f}")
txt = '\n'.join(out); print(txt); open(f'{R}/report_{TAG}.txt', 'w').write(txt + '\n')
