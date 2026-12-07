"""Whale rule + 'trusted whale': buy only if a triggering whale wallet already made >= K whale buys (>=15 SOL, non-creator,
after slot 2, <=180 s) before this launch's create (point-in-time). Sources: c2 parity replays (30 Nov-6 Dec) +
whaleexit replay (7 Dec), outcomes = res.parquet out_ret/out_secs (engine +30/-20/120). 0.03 SOL, max 5 open."""
import json, glob, collections, numpy as np, pandas as pd
F = sorted(glob.glob('/root/.hermes/cache/scratch/whalec2/rp_P2_final/2026-*.jsonl')) + ['/root/.hermes/cache/scratch/whaleexit/rp/2026-12-07.jsonl']
L = {}; W = {}
for f in F:
    for l in open(f):
        d = json.loads(l)
        if d['type'] == 'dec': L[d['mint']] = (d['t0'], d['dev4'] if d.get('dev_sol') else None)
        elif d['type'] == 'whale': W[(d['mint'], d['user'], d['ets'])] = d
WH = sorted(W.values(), key=lambda w: w['ets'])
print('launches', len(L), 'whale buys', len(WH), 'from', pd.to_datetime(min(v[0] for v in L.values()), unit='s'))
R = pd.read_parquet('/root/.hermes/cache/scratch/whaleexit/res.parquet')
R = R[R.ok == True].sort_values('t0', kind='stable').reset_index(drop=True)
# whales per launch, per wallet history
by_launch = collections.defaultdict(list); hist = collections.defaultdict(list); groups = collections.defaultdict(list)
for w in WH:
    by_launch[w['mint']].append(w); hist[w['user']].append((w['ets'], L.get(w['mint'], (0, None))[1], w['mint']))
dev_launch = collections.defaultdict(list)
for m, (t0, k) in L.items():
    if k: dev_launch[k].append((t0, m))
def triggers(m):
    t0, k = L[m]; out = []
    for t, mm in dev_launch.get(k, []):
        if t0 - 3600 <= t < t0 or (t == t0 and mm != m and False):
            out += [w for w in by_launch.get(mm, []) if w['ets'] <= t0]
    return t0, out
def trusted(m, K, mode):
    t0, tw = triggers(m)
    for w in tw:
        h = [x for x in hist[w['user']] if x[0] <= t0]
        if mode == 'buys' and len(h) >= K: return True
        if mode == 'groups' and len({x[1] for x in h}) >= K: return True
        if mode == 'coins24' and len([x for x in h if x[0] >= t0 - 86400]) >= K: return True
    return False
def sim(sel):
    ts = R.t0.values; open_ = []; take = []
    for i in np.where(sel)[0]:
        open_ = [e for e in open_ if e > ts[i]]
        if len(open_) >= 5: continue
        open_.append(ts[i] + 2 + R.out_secs.values[i]); take.append(i)
    p = 0.03 * (R.out_ret.values[take] + 0.006) - 0.0006
    c = np.cumsum(p); dd = float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c)) if len(c) else 0
    byd = pd.Series(p).groupby(R.day.values[take]).sum()
    return len(take), p.sum(), dd, byd
ok = R.mint.isin(L.keys()).values
print('signals', len(R), 'with launch info', ok.sum())
V = {'live (any whale)': np.ones(len(R), bool)}
for K in (2, 3, 5):
    V[f'whale has >= {K} whale buys'] = np.array([o and trusted(m, K, 'buys') for m, o in zip(R.mint, ok)])
for K in (2, 3):
    V[f'whale pumped >= {K} groups'] = np.array([o and trusted(m, K, 'groups') for m, o in zip(R.mint, ok)])
V['whale >= 3 buys in last 24h'] = np.array([o and trusted(m, 3, 'coins24') for m, o in zip(R.mint, ok)])
V['c2 (wallet link)'] = R.c2.fillna(False).values.astype(bool)
V['c2 + whale >= 3 buys'] = V['c2 (wallet link)'] & V['whale has >= 3 whale buys']
rows = []
for k, s in V.items():
    n, pl, dd, byd = sim(s); rows.append((k, n, pl, dd, byd))
    print(f'{k:30s} buys {n:5d}  P&L {pl:+6.2f}  worst drop {dd:4.2f}  | ' + ' '.join(f'{d[5:]} {v:+.2f}' for d, v in byd.items()))
# DD3RiC check
u = 'DD3RiCeraD66gPZjpDooKAz2SVVM2EG9cKhW9okAbqNt'
print('\nDD3RiC whale buys seen:', [(pd.to_datetime(x[0], unit='s').strftime('%m-%d %H:%M'), x[2][:6]) for x in hist.get(u, [])])
trig_dd = [m for m in R.mint if m in L and any(w['user'] == u for w in triggers(m)[1])]
x = R[R.mint.isin(trig_dd)]
print(f'buy signals triggered by DD3RiC: {len(x)}, P&L if all bought {(0.03*(x.out_ret+0.006)-0.0006).sum():+.3f}, '
      f'blocked by ">=3 buys": {int((~V["whale has >= 3 whale buys"][R.mint.isin(trig_dd).values]).sum())}')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(12, 6))
for k in ['live (any whale)', 'whale has >= 2 whale buys', 'whale has >= 3 whale buys', 'whale has >= 5 whale buys', 'c2 (wallet link)']:
    s = V[k]; ts = R.t0.values; open_ = []; take = []
    for i in np.where(s)[0]:
        open_ = [e for e in open_ if e > ts[i]]
        if len(open_) >= 5: continue
        open_.append(ts[i] + 2 + R.out_secs.values[i]); take.append(i)
    p = 0.03 * (R.out_ret.values[take] + 0.006) - 0.0006
    n, pl, dd, _ = [r for r in rows if r[0] == k][0][1:]
    ax.plot(pd.to_datetime(ts[take], unit='s'), np.cumsum(p), lw=2.4 if k.startswith('live') else 1.6,
            color='black' if k.startswith('live') else None, label=f'{k}: {pl:+.2f} SOL, worst drop {dd:.2f}, {n} buys')
ax.axhline(0, color='k', lw=.5); ax.grid(alpha=.3); ax.legend(fontsize=9, loc='upper left'); ax.set_ylabel('cumulative SOL at 0.03 / buy')
ax.set_title('Whale rule: trust a whale only after N earlier whale buys (point in time), 30 Nov - 7 Dec')
plt.tight_layout(); plt.savefig('/root/aiden-bot/research/whaleexit/pnl_trusted.png', dpi=100)
