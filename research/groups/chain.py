import json, pandas as pd, numpy as np, glob
S = '/root/.hermes/cache/scratch/groups'
X = pd.read_parquet(f'{S}/why.parquet'); T = pd.DataFrame([json.loads(l) for l in open(f'{S}/trace.jsonl')])
CR = pd.read_parquet(f'{S}/all_cr.parquet', columns=['mint', 'creator', 'ts'])
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ret', 'secs']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-11-2*.parquet'))])
CR = CR.merge(L, on='mint', how='left')
ix = CR.sort_values('ts').groupby('creator')
cr_launch = {w: g[['ts', 'ret', 'secs']].to_numpy() for w, g in ix}
sent = T[T.kind == 'creator'].dropna(subset=['sent_to']).set_index('sent_to').wallet.to_dict()   # intermediate -> rug creator
tc = T[T.kind == 'creator'].merge(X[['mint', 't0', 'cls', 'net_sol']], on='mint', suffixes=('', '_c'))
res = []
for r in tc.itertuples():
    f = r.funder if isinstance(r.funder, str) else None
    d = dict(cls=r.cls, has_f=f is not None, t0=r.t0_c, net=r.net_sol)
    for hop, w in [(1, f), (2, sent.get(f) if f else None)]:
        if not w or w not in cr_launch: continue
        a = cr_launch[w]; a = a[(a[:, 0] < r.t0_c) & (a[:, 0] >= r.t0_c - 3600)]
        if len(a):
            last = a[-1]; d.setdefault('hop', hop); d['prev_age_s'] = r.t0_c - last[0]
            d['prev_rug_visible'] = bool(np.any((a[:, 1] < -0.4) & (a[:, 0] + np.nan_to_num(a[:, 2], nan=150) < r.t0_c)))
            d['prev_ret_known'] = bool(np.any(~np.isnan(a[:, 1])))
            break
    res.append(d)
R = pd.DataFrame(res)
for g, x in R.groupby('cls'):
    print(g, 'traced', len(x), 'funder found', int(x.has_f.sum()), 'funder = recent (<=1h) pump creator: hop1', int((x.hop == 1).sum()), 'hop2', int((x.hop == 2).sum()),
          'median age of that previous launch (s)', x.prev_age_s.median(), '| prev launch had a VISIBLE rug before our t0', int(x.prev_rug_visible.fillna(False).sum()), 'of', int(x.prev_ret_known.fillna(False).sum()), 'with known ret')
