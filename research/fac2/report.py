"""Tables from eval2 runs: per period mean over seeds, worst-seed DD, seeds with smaller DD than OFF; ranked by mean DD then SOL/day.
    python report.py TAG [PERIODS]"""
import sys, pandas as pd, numpy as np
R = '/root/aiden-bot/research/fac2'
TAG = sys.argv[1]; PERS = (sys.argv[2] if len(sys.argv) > 2 else 'NEW,NEW2,TEST,TUNE').split(',')
G = pd.read_csv(f'{R}/runs_{TAG}.csv')
out = []
for per in PERS:
    g = G[G.per == per]
    off = g[g.rule == 'OFF (purple, no veto)'].set_index('seed')
    rows = []
    for rn, x in g.groupby('rule'):
        x = x.set_index('seed')
        rows.append(dict(rule=rn, sol=x.sol.mean(), dd=x.dd.mean(), dd_worst=x.dd.min(), sol_min=x.sol.min(),
                         better=int((x.dd > off.dd.reindex(x.index) + 1e-9).sum()), nseed=len(x), ratio=x.sol.mean() / abs(x.dd.mean()) if x.dd.mean() < 0 else np.nan,
                         buys=x.n.mean(), rug=x.rug.mean() * 100, skip=x.skipped.mean(), sk_rug=x.sk_rug.mean() * 100, sk_v2=x.sk_v2.mean(), sk_win=x.sk_win.mean()))
    T = pd.DataFrame(rows).sort_values(['dd', 'sol'], ascending=[False, False])
    out.append(f'\n== {per} (SIMULATED, mean of {T.nseed.max()} seeds; DD = max drawdown SOL inside the period; better = seeds with smaller DD than OFF)')
    out.append(f"{'rule':24s} {'SOL/day':>7s} {'minSeed':>7s} {'maxDD':>7s} {'worstDD':>7s} {'SOL/|DD|':>8s} {'better':>6s} {'buys/d':>6s} {'rug%':>5s} {'skip/d':>6s} {'skRug%':>6s} {'skV2/d':>6s} {'skWin/d':>7s}")
    for r in T.itertuples():
        out.append(f"{r.rule:24s} {r.sol:+7.3f} {r.sol_min:+7.3f} {r.dd:+7.3f} {r.dd_worst:+7.3f} {r.ratio:8.2f} {r.better:3d}/{r.nseed} {r.buys:6.1f} {r.rug:5.1f} {r.skip:6.1f} {r.sk_rug:6.1f} {r.sk_v2:6.2f} {r.sk_win:7.2f}")
txt = '\n'.join(out); print(txt); open(f'{R}/report_{TAG}.txt', 'w').write(txt + '\n')
