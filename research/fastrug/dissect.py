"""Today's (2 Dec 00:00 -> 12:00 UTC, exact relay-decoded labels from fastrug/cache) rugs we BOUGHT live, by type, vs earlier days.
Types (labels.py): F1 = transfer-wallet dump, F2 = slot 0-1 buyers' coordinated dump, U = unbought sellers (old factory = F1/F2/U);
v2 = 'solo fast dump' (one slot-0/dev wallet dumps alone <= 10 s; labels2.py); D = creator dump, S = one slot 0-1 buyer, O = other.
Real trades: data-live/trades.jsonl dry=false probe=false, last row per id, chain_net_sol. -> dissect.txt, dissect_coins.csv"""
import json, numpy as np, pandas as pd, glob
R = '/root/aiden-bot/research/fastrug'
S0 = 1795478400; E1 = 1796169600; E2 = E1 + 12 * 3600
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe'): T[t['id']] = t
rows = []
for t in T.values():
    if t['opened_at'] < S0 or t['state'] not in ('closed', 'failed', 'stranded'): continue
    net = t.get('chain_net_sol'); net = t.get('net_sol') if net is None else net
    rows.append(dict(id=t['id'], mint=t['mint'], name=t.get('name'), at=t['opened_at'], t0=t['t0'], leg=(t.get('stack') or {}).get('leg', 1),
                     net=net or 0.0, ret=t.get('ret'), size=t.get('size_sol'), state=t['state'], why=(t.get('sale') or {}).get('reason')))
L = pd.DataFrame(rows).sort_values('at').reset_index(drop=True)
Lb = pd.read_parquet(f'{R}/cache/labels.parquet', columns=['mint', 'ret', 'rug', 'type', 'lab', 'fac', 'h_creator', 'h_b01', 'h_unbought', 'trig_n_sellers']).drop_duplicates('mint').set_index('mint')
Lm = pd.read_parquet(f'{R}/cache/cache_m/labels.parquet', columns=['mint', 'v2']).drop_duplicates('mint').set_index('mint')
LA = pd.concat([pd.read_parquet(f, columns=['mint', 'creator', 'dev_sol', 's_rsr_sol', 's_buy_sol', 'name', 'symbol']) for f in
                sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-11-2*.parquet')) + sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-1[12]-[03]*.parquet')) +
                [f'{R}/pl/launches/2026-12-02.parquet']]).drop_duplicates('mint').set_index('mint')
L['rug'] = L.ret.fillna(0) < -0.4
L['type'] = Lb.type.reindex(L.mint).to_numpy(); L['fac'] = (Lb.fac.reindex(L.mint) == 1).to_numpy(); L['v2'] = (Lm.v2.reindex(L.mint) == 1).to_numpy()
L['lab_ret'] = Lb.ret.reindex(L.mint).to_numpy()
for c in ('dev_sol', 's_rsr_sol', 's_buy_sol'): L[c] = LA[c].reindex(L.mint).to_numpy()
L['cls'] = np.where(~L.rug, 'not rug', np.where(L.fac, 'old factory', np.where(L.v2, 'solo fast dump', 'other rug')))
L['day'] = pd.to_datetime(L['at'], unit='s').dt.strftime('%m-%d')
# decisions for fac_p (shadow when off)
Dd = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if (d.get('at') or 0) >= S0 and d.get('want'): Dd[d['mint']] = d
L['fac_p'] = L.mint.map(lambda m: Dd.get(m, {}).get('fac_p'))
L.to_csv(f'{R}/dissect_coins.csv', index=False)
out = []
pr = lambda s: (print(s), out.append(s))
known = L[L.lab_ret.notna() | (L['at'] < E1)]
pr('REAL live legs per day: legs, rug legs %, by class (legs) and SOL of rug legs   [2 Dec = 00:00-12:00 UTC, labelled from relay]')
pr(f"{'day':6s} {'legs':>5s} {'rug%':>5s} {'oldFac':>6s} {'solo':>5s} {'other':>5s} {'rugSOL':>7s} {'oldSOL':>7s} {'soloSOL':>7s} {'othSOL':>7s} {'net':>7s}")
for dname, g in L[L['at'] < E2].groupby('day'):
    r = g[g.rug]
    pr(f"{dname:6s} {len(g):5d} {100*g.rug.mean():5.1f} {int((r.cls=='old factory').sum()):6d} {int((r.cls=='solo fast dump').sum()):5d} {int((r.cls=='other rug').sum()):5d} "
       f"{r.net.sum():+7.3f} {r[r.cls=='old factory'].net.sum():+7.3f} {r[r.cls=='solo fast dump'].net.sum():+7.3f} {r[r.cls=='other rug'].net.sum():+7.3f} {g.net.sum():+7.3f}")
Tday = L[(L['at'] >= E1) & (L['at'] < E2)]
R2 = Tday[Tday.rug]
pr(f"\n2 Dec 00-12 UTC: {len(Tday)} legs on {Tday.mint.nunique()} coins, rug legs {len(R2)} ({100*len(R2)/len(Tday):.0f}%) on {R2.mint.nunique()} coins, rug SOL {R2.net.sum():+.3f}, all {Tday.net.sum():+.3f}")
pr('rug legs by detailed type (labels.py): ' + ', '.join(f'{k} {v}' for k, v in R2.type.fillna('?').value_counts().items()))
pr('rug legs by leg: ' + ', '.join(f'leg{k} {v} ({R2[R2.leg==k].net.sum():+.3f})' for k, v in R2.leg.value_counts().sort_index().items()))
pr('live fac_p of rugged coins (shadow): median ' + f"{R2.drop_duplicates('mint').fac_p.median():.2f}; share >= 0.2: {(R2.drop_duplicates('mint').fac_p >= 0.2).mean():.0%}, >= 0.3: {(R2.drop_duplicates('mint').fac_p >= 0.3).mean():.0%}")
pr(f"rug coins: creator buy median {R2.drop_duplicates('mint').dev_sol.median():.2f} SOL, SOL in curve at slot 1 median {R2.drop_duplicates('mint').s_rsr_sol.median():.1f}; "
   f"non-rug coins: dev {Tday[~Tday.rug].drop_duplicates('mint').dev_sol.median():.2f}, curve {Tday[~Tday.rug].drop_duplicates('mint').s_rsr_sol.median():.1f}")
pr('\nnames of 2 Dec rugged coins (legs, SOL, class/type, fac_p):')
for nm, g in R2.groupby(R2.name.fillna('?').str.lower()):
    pr(f"  {nm[:22]:22s} {len(g):2d} {g.net.sum():+.3f} {g.cls.iloc[0]}/{g.type.iloc[0]} p={g.fac_p.iloc[0] if g.fac_p.iloc[0] is not None else float('nan'):.2f}")
# market-wide: busy launches rug share and type mix per day
Lall = Lb.join(LA[['s_rsr_sol']], how='inner')
Lall['day'] = pd.read_parquet(f'{R}/cache/labels.parquet', columns=['mint', 'day']).drop_duplicates('mint').set_index('mint').day.reindex(Lall.index)
Lall['v2'] = (Lm.v2.reindex(Lall.index) == 1)
B = Lall[Lall.s_rsr_sol >= 8]
g = B.groupby('day').agg(busy=('rug', 'size'), rug=('rug', 'mean'), fac=('fac', 'mean'), v2=('v2', 'mean'))
g['other'] = g.rug - g.fac - g.v2
pr('\nMARKET busy launches (>= 8 SOL at slot 1): rug %, old factory %, solo fast dump %, other rug %')
pr((g[['busy']].join((100 * g[['rug', 'fac', 'v2', 'other']]).round(1))).tail(10).to_string())
open(f'{R}/dissect.txt', 'w').write('\n'.join(out) + '\n')
