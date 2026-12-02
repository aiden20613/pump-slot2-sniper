"""P&L chart: actual live net vs early-warning rules (fetched trades exact, unfetched imputed from same-class deltas, mean of 200 draws)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = '/root/.hermes/cache/scratch/earlywarn'
E = pd.read_parquet(f'{S}/events.parquet'); R = pd.read_parquet(f'{S}/res.parquet')
okid = set(E[E.complete & E.have].id)
base = R[(R.rule == 'W1') & (R.d == 1)].sort_values('closed_at').reset_index(drop=True)
t = pd.to_datetime(base.closed_at, unit='s')
rng = np.random.default_rng(3)
def mdd(c):
    return float((c - np.maximum.accumulate(np.concatenate([[0], c]))[1:]).min())
fig, ax = plt.subplots(figsize=(11, 5.5))
c0 = np.cumsum(base.net.to_numpy()); ax.plot(t, c0, color='black', lw=2, label=f'actual live: {c0[-1]:+.2f} SOL, max DD {mdd(c0):.2f}')
for rule, d, col in [('W4', 1, 'tab:red'), ('W1p', 1, 'tab:blue'), ('W2_1p', 1, 'tab:green'), ('SKIP_W2_1', 0, 'tab:olive'), ('SKIP_W1', 0, 'tab:purple')]:
    g = R[(R.rule == rule) & (R.d == d) & R.id.isin(okid)].copy(); g['dl'] = g.net_w - g.net
    known = g.set_index('id').dl.to_dict(); dret = {c: (g[g.cls == c].dl / g[g.cls == c]['size']).to_numpy() for c in ('rug', 'win', 'flat')}
    paths = []
    for it in range(200):
        v = base.net.to_numpy().copy()
        for i, rr in enumerate(base.itertuples()):
            v[i] += known[rr.id] if rr.id in known else rng.choice(dret[rr.cls]) * rr.size
        paths.append(np.cumsum(v))
    P = np.array(paths); m = P.mean(0)
    ax.plot(t, m, color=col, lw=1.4, label=f'{rule}' + (f' d={d}' if d else '') + f': {m[-1]:+.2f} SOL, max DD {np.median([mdd(p) for p in P]):.2f}')
ax.set_title('SIMULATED early-warning sells on Aiden\'s real live trades (24-28 Nov, 1,523 trades, real sizes)\n'
             'fetched trades exact; others imputed from same-class fetched trades (mean of 200 draws)', fontsize=10)
ax.set_ylabel('cumulative SOL'); ax.axhline(0, color='grey', lw=0.5); ax.legend(fontsize=8, loc='upper left')
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(f'{S}/pnl_earlywarn.png', dpi=110)
print(f'{S}/pnl_earlywarn.png')
