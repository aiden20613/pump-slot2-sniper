"""Live score-tier sizing vs flat 0.05 on the SAME real trades since the tiers switch (25 Nov ~23:15 UTC).
flat = (net + fixed) * 0.05 / size - fixed, fixed = tx_costs (not scaled). Last row per id. Chart: scratch/clf/tiers_vs_flat_live.png"""
import json, time, numpy as np, pandas as pd
S = 1795648512
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= S: T[t['id']] = t
X = pd.DataFrame([t for t in T.values() if t['state'] in ('closed', 'failed', 'stranded')]).sort_values('opened_at')
X['net'] = X.net_sol.fillna(0); X['fixed'] = X.tx_costs.fillna(0) / 1e9
X['flat'] = (X.net + X.fixed) * 0.05 / X.size_sol - X.fixed
X['day'] = pd.to_datetime(X.opened_at, unit='s').dt.strftime('%m-%d')
def dd(v):
    c = np.cumsum(v); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min())
print(time.strftime('now %m-%d %H:%M UTC', time.gmtime()), '| trades since tiers start', len(X))
G = {0.02125: 'half 0.02125', 0.0425: 'normal 0.0425', 0.085: 'double 0.085'}
for s, g in X.groupby(X.size_sol.round(5)):
    print(f"  {str(G.get(s, s)):14s}: {len(g):4d} trades, per buy {g.ret.mean()*100:+.1f}%, wins {(g.ret>0).sum()}, rugs {(g.ret<-.4).sum()} ({(g.ret<-.4).mean()*100:.0f}%), net {g.net.sum():+.4f} SOL")
print(f"DYNAMIC (actual): net {X.net.sum():+.4f}, max DD {dd(X.net):+.4f}, SOL at work {X.size_sol.sum():.2f}, SOL/day per |DD| {X.net.sum()/((X.opened_at.max()-S)/86400)/abs(dd(X.net)):.2f}")
print(f"FIXED 0.05      : net {X.flat.sum():+.4f}, max DD {dd(X.flat):+.4f}, SOL at work {0.05*len(X):.2f}, SOL/day per |DD| {X.flat.sum()/((X.opened_at.max()-S)/86400)/abs(dd(X.flat)):.2f}")
D = X.groupby('day').agg(n=('net', 'size'), dyn=('net', 'sum'), fix=('flat', 'sum'))
D['dyn_dd'] = X.groupby('day').net.apply(lambda v: dd(v.to_numpy())); D['fix_dd'] = X.groupby('day').flat.apply(lambda v: dd(v.to_numpy()))
print(D.round(3).to_string())
import subprocess
X[['opened_at', 'net', 'flat']].to_parquet('/root/.hermes/cache/scratch/tvf.parquet')
subprocess.run(['/root/.hermes/venvs/img/bin/python', '-c', '''
import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
X = pd.read_parquet("/root/.hermes/cache/scratch/tvf.parquet"); t = pd.to_datetime(X.opened_at, unit="s")
fig, ax = plt.subplots(figsize=(11, 5)); ax.plot(t, X.net.cumsum(), lw=2.2, c="k", label="dynamic (score tiers, actual)")
ax.plot(t, X.flat.cumsum(), c="tab:orange", label="fixed 0.05 (same trades)"); ax.grid(alpha=.3); ax.legend(); ax.set_ylabel("cumulative SOL")
ax.set_title("Live: dynamic vs fixed sizing on the same real trades"); fig.tight_layout(); fig.savefig("/root/.hermes/cache/scratch/clf/tiers_vs_flat_live.png", dpi=110)
'''], check=True)
