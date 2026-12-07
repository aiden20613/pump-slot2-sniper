"""MACHINE-RUG labels = old factory (rug-study types F1/F2/U, learner/fac/labels.py) + NEW 'solo fast dump' (v2), 9 Oct .. 1 Dec.
v2 rule (hindsight, label only): rug (ret < -0.4) that is NOT old factory, and in the dump window (trigger slot-3 .. trigger slot,
trigger = first slot after our slot-2 entry with price <= 0.8 x entry, labels.py) ONE wallet sold >= 80% of the SOL, that wallet
entered at slot 0 (the creator's own dev buy, or a buyer in the create's slot = bundled with the create) with >= 3 SOL, and the
dump trigger came <= 10 s after the create.
-> cache_m/labels.parquet (same rows/columns as pipeline-fac/cache/labels.parquet, fac = machine label, + fac_old, v2, dumper cols)
   v2_per_day.csv, labels_m.txt
"""
import glob, os, numpy as np, pandas as pd
C = '/root/aiden-bot/research/fastrug/cache'; O = '/root/aiden-bot/research/fastrug/cache/cache_m'
os.makedirs(O, exist_ok=True)
L = pd.read_parquet(f'{C}/labels.parquet')
assert (L.mid.to_numpy() == np.arange(len(L))).all()
LA = pd.concat([pd.read_parquet(f, columns=['mint', 'creator', 'dev_sol']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet')) + sorted(glob.glob('/root/aiden-bot/research/fastrug/pl/launches/*.parquet'))]).drop_duplicates('mint')
X = L[['mid', 'mint', 'ts', 'rug', 'lab']].merge(LA, on='mint', how='left')
rugmid = set(X.mid[X.rug == True])
T = pd.concat([d for d in (pd.read_parquet(f, columns=['mid', 'slot', 'rel', 'sig', 'ei', 'is_buy', 'sol', 'user', 'ets', 'vsr', 'vtr', 'recv_us'])
                           for f in sorted(glob.glob(f'{C}/rt/*.parquet'))) if len(d)], ignore_index=True)
T['mid'] = T.mid.astype(np.int64); T = T.drop_duplicates(['sig', 'ei']); T = T[T.mid.isin(rugmid)]
T = T.merge(X[['mid', 'ts', 'creator', 'dev_sol']], on='mid')
T['t'] = T.ets - T.ts; T['px'] = T.vsr.astype(float) / T.vtr.astype(float)
T = T.sort_values(['mid', 'slot', 'recv_us', 'ei']).reset_index(drop=True)
print('rug trades', len(T), 'rugs', T.mid.nunique(), flush=True)
rows = []
for mid, g in T.groupby('mid', sort=False):
    u = g.user.to_numpy(object); ib = g.is_buy.to_numpy(); rel = g.rel.to_numpy(); sl = g.slot.to_numpy(); sol = g.sol.to_numpy(); t = g.t.to_numpy(); px = g.px.to_numpy()
    c = g.creator.iloc[0]
    pre = rel <= 2
    if not pre.any(): continue
    pe = px[pre][-1]; post = (rel > 2) & (t <= 120)
    k = np.nonzero(post & (px <= 0.8 * pe))[0]
    if not len(k): continue
    cs = sl[k[0]]; win = (ib == 0) & (sl >= cs - 3) & (sl <= cs)
    tot = sol[win].sum()
    if tot <= 0: continue
    ss = pd.Series(sol[win]).groupby(u[win]).sum().sort_values(ascending=False)
    dm = ss.index[0]
    b = (ib == 1) & (u == dm)
    firstrel = int(rel[b].min()) if b.any() else -1
    role = 'creator' if dm == c else ('unbought' if firstrel < 0 else f'b{min(firstrel, 3)}')
    own = float(g.dev_sol.iloc[0]) if dm == c else float(sol[b & (rel == 0)].sum())
    mc = px * 1e6
    rows.append(dict(mid=mid, d_top_share=ss.iloc[0] / tot, d_role=role, d_own_buy=own, d_dumper=dm, d_t=float(t[k[0]]), d_sol=tot,
                     peak_mc=float(mc[:k[0]].max()), n_sellers=len(ss)))
B = pd.DataFrame(rows)
L = L.merge(B, on='mid', how='left')
v2 = (L.lab == 'other_rug') & (L.d_top_share >= 0.8) & L.d_role.isin(['creator', 'b0']) & (L.d_own_buy >= 3) & (L.d_t <= 10)
L['fac_old'] = L.fac
L['v2'] = v2.astype(float); L.loc[L.lab.isna(), 'v2'] = np.nan
L['fac'] = np.where(L.lab.isna(), np.nan, ((L.fac_old == 1) | v2).astype(float))
L = L.sort_values('mid').reset_index(drop=True)
L.to_parquet(f'{O}/labels.parquet')
pdy = L.groupby('day').agg(launches=('mint', 'size'), rugs=('rug', 'sum'), old_factory=('fac_old', 'sum'), v2=('v2', 'sum'),
                           machine=('fac', 'sum'), other=('lab', lambda s: (s == 'other_rug').sum()))
pdy['v2_of_other'] = (pdy.v2 / pdy.other).round(2); pdy['machine_share_rugs'] = (pdy.machine / pdy.rugs).round(3)
pdy.to_csv(f'{O}/../v2_per_day.csv')
print(pdy.to_string())
