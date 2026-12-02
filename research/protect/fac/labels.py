"""Factory LABELS for every launch 9 Oct -> 28 Nov from the relay (hindsight, labels only), with the rug study's exact type rules
(rugstudy/beh.py h_crash_share_* + rugstudy/types2.py trigger-slot rules; U merged into F1 as in rugstudy/slot1_look.py).
rug = ret < -0.4 (launch tables). Per rug: entry = last price at rel <= 2; trigger slot = first slot after entry (rel > 2, t <= 120 s)
whose trade price is <= 0.8 x entry; window = sells in trigger slot-3..trigger slot.
-> F/labels.parquet: mint, mid, day, ts, ret, secs, gap, rug, type2, lab (factory / other_rug / not_rug / NaN), fac (0/1), vis
   + research/factory/STAGE_1 labels part, labels_per_day.csv
"""
import glob, sys, numpy as np, pandas as pd
F = '/root/.hermes/cache/scratch/protect/fac'; O = '/root/aiden-bot/research/protect/fac'
T = pd.read_parquet(f'{F}/targets.parquet', columns=['mid', 'mint'])
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'creator', 'ret', 'secs', 'gap', 'day']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))],
              ignore_index=True).drop_duplicates('mint', keep='first').merge(T, on='mint', validate='1:1').sort_values('mid').reset_index(drop=True)
R = pd.concat([d for d in (pd.read_parquet(f) for f in sorted(glob.glob(f'{F}/rt/*.parquet'))) if len(d)], ignore_index=True)
R['mid'] = R.mid.astype(np.int64); R = R.drop_duplicates(['sig', 'ei'])
print('rug trades', len(R), 'mints', R.mid.nunique(), 'rugs', int((L.ret < -0.4).sum()), flush=True)
R['px'] = R.vsr.astype(float) / R.vtr.astype(float)
R['t'] = R.ets - L.ts.to_numpy()[R.mid.to_numpy()]
R = R.sort_values(['mid', 'slot', 'recv_us', 'ei']).reset_index(drop=True)
cr = L.creator.to_numpy(object)
rows = []
for mid, g in R.groupby('mid', sort=False):
    c = cr[mid]; d = dict(mid=mid)
    users = g.user.to_numpy(object); ib = g.is_buy.to_numpy(); rel = g.rel.to_numpy(); slot = g.slot.to_numpy(); sol = g.sol.to_numpy(); t = g.t.to_numpy(); px = g.px.to_numpy()
    role = {}; role2 = {}
    for u, b, r in zip(users, ib, rel):
        if u in role: continue
        role[u] = 'creator' if u == c else ('unbought' if not b else ('b01' if r <= 1 else ('b2' if r == 2 else 'late')))
        role2[u] = 'dev' if u == c else ('unb' if not b else ('s01' if r <= 1 else 'late'))
    pre = rel <= 2
    if not pre.any(): rows.append(d); continue
    pe = px[pre][-1]
    post = (rel > 2) & (t <= 120)
    if not post.any(): rows.append(d); continue
    x = px[post] / pe; k = np.nonzero(x <= 0.8)[0]
    if not len(k): rows.append(d); continue
    cslot = slot[post][k[0]]; d['h_t_stop'] = t[post][k[0]]; d['cslot_rel'] = int(rel[post][k[0]])
    sell = ib == 0
    win = sell & (slot >= cslot - 3) & (slot <= cslot); trig = sell & (slot == cslot)
    tot = sol[win].sum()
    rw = np.array([role[u] for u in users]); r2 = np.array([role2[u] for u in users])
    for ro in ('creator', 'b01', 'unbought'):
        d[f'h_{ro}'] = sol[win & (rw == ro)].sum() / tot if tot > 0 else np.nan
    ts_ = sol[trig].sum()
    d['trig_share'] = ts_ / tot if tot else np.nan
    d['trig_n_sellers'] = len(set(users[trig]))
    d['trig_crew_sellers'] = len(set(users[trig & np.isin(r2, ['dev', 's01', 'unb'])]))
    d['h_n_unb_sellers'] = len(set(users[sell & (rw == 'unbought') & (t <= 120)]))
    rows.append(d)
B = pd.DataFrame(rows)
X = L.merge(B, on='mid', how='left')
def typ(r):
    if r.trig_crew_sellers != r.trig_crew_sellers:  # no trigger found
        dv = b = u = np.nan; coord = False
    else:
        coord = (r.trig_crew_sellers >= 3) and (r.trig_share >= 0.6)
    u = r.h_unbought; dv = r.h_creator; b = r.h_b01
    crew = (dv or 0) + (b or 0) + (u or 0)
    u = u or 0; dv = dv or 0; b = b or 0
    if coord and crew >= 0.7 and u >= 0.3: return 'F1'
    if coord and crew >= 0.7: return 'F2'
    if dv >= 0.5: return 'D'
    if b >= 0.5: return 'S'
    if u >= 0.5: return 'U'
    return 'O'
X['rug'] = X.ret < -0.4
X['type2'] = None
m = X.rug.to_numpy()
X.loc[m, 'type2'] = X[m].apply(typ, axis=1).to_numpy()
X['type'] = X.type2.replace({'U': 'F1'})
X['lab'] = np.where(X.ret.isna(), None, np.where(X.rug & X.type.isin(['F1', 'F2']), 'factory', np.where(X.rug, 'other_rug', 'not_rug')))
X['fac'] = (X.lab == 'factory').astype(float); X.loc[X.lab.isna(), 'fac'] = np.nan
X['vis'] = np.where(X.ret.isna() | X.gap.fillna(False).astype(bool), np.inf, np.where(X.rug, X.ts + 2 + X.secs.fillna(0), X.ts + 150.0))
X.drop(columns=['creator']).to_parquet(f'{F}/labels.parquet')
# ---- checks + per-day table
out = []
W = X[(X.ts >= 1795694400) & (X.ts < 1795780800)]
out.append('Study window 26 Nov 12:00 -> 27 Nov 12:00 (study: rugs 806, F1 345, F2 284, S 88, D 74, O 15):')
out.append('  ours: rugs %d, %s' % (int(W.rug.sum()), W[W.rug].type.value_counts().to_dict()))
st = pd.read_parquet('/root/aiden-bot/research/rugstudy/out/types_final.parquet') if False else None
X['busy'] = np.nan
pdays = X.groupby('day').agg(launches=('mint', 'size'), rugs=('rug', 'sum'), F1=('type', lambda s: (s == 'F1').sum()), F2=('type', lambda s: (s == 'F2').sum()),
                             other=('lab', lambda s: (s == 'other_rug').sum()), no_trig=('type2', lambda s: 0))
pdays['factory'] = pdays.F1 + pdays.F2; pdays['fac_share_rugs'] = (pdays.factory / pdays.rugs).round(3); pdays['fac_per_1k'] = (1000 * pdays.factory / pdays.launches).round(1)
pdays = pdays.drop(columns='no_trig'); pdays.to_csv(f'{O}/labels_per_day.csv')
out.append(pdays.to_string())
txt = '\n'.join(out); print(txt); open(f'{O}/labels.txt', 'w').write(txt + '\n')
