"""Checks aiden-live's rug memory (aiden-live rugmem-replay output) against the backtest on one recorded day.
  python check_replay.py REPLAY.jsonl DAY
1) rug events vs pipeline/launches/DAY.parquet rows with ret < -0.4 (mint, visible time ts + 2 + secs, ret)
2) every trigger exit vs the parquet's take-profit / stop-loss rows (ret, secs)
3) folded keys vs research/rugmem/feats.parquet k_nm / k_sy
4) the C10 check on every launch vs feats (nm_since_rug <= 10 | sy_since_rug <= 10), and on the fp picks
   (picks_all.parquet: base picks the option base+C10 dropped, per seed)
"""
import sys, json
import numpy as np, pandas as pd

rp, day = sys.argv[1], sys.argv[2]
W = 10
R = [json.loads(l) for l in open(rp)]
E = pd.DataFrame([r for r in R if r['type'] == 'exit'])
D = pd.DataFrame([r for r in R if r['type'] == 'dec']).drop_duplicates('mint')
L = pd.read_parquet(f'/root/aiden-bot/pipeline/launches/{day}.parquet', columns=['mint', 'ts', 'name', 'symbol', 'ret', 'secs', 'why', 'gap'])
L = L.drop_duplicates('mint')
day0 = pd.Timestamp(day, tz='UTC').timestamp(); day1 = day0 + 86400
print(f'== {day}: parquet launches {len(L)}, replay in-scope decisions on the day {((D.t0 >= day0) & (D.t0 < day1)).sum()}')
print(f'   launches in parquet missing from the replay: {(~L.mint.isin(D.mint)).sum()}; replay launches of the day not in parquet: '
      f'{(~D[(D.t0 >= day0) & (D.t0 < day1)].mint.isin(L.mint)).sum()}')

# 1) rugs
Lr = L[(L.ret < -0.4) & ~L.gap.fillna(False)].copy(); Lr['vis'] = Lr.ts + 2 + Lr.secs
Er = E[E.rug & (E.t0 >= day0) & (E.t0 < day1)]
m = Lr.merge(Er[['mint', 'vis', 'ret', 'secs']], on='mint', how='outer', suffixes=('_bt', '_live'), indicator=True)
both = m[m._merge == 'both']
print(f'\n1) rugs: backtest {len(Lr)}, live tracker {len(Er)}, both {len(both)} '
      f'(= {len(both)/len(Lr)*100:.1f}% of backtest rugs found; {len(both)/max(len(Er),1)*100:.1f}% of live rugs are backtest rugs)')
dv = both.vis_live - both.vis_bt
print(f'   visible-time difference live - backtest (s): exact {int((dv == 0).sum())}, |d|<=1 {(dv.abs() <= 1).sum()}, max |d| {dv.abs().max()}')
print(f'   ret difference max |d| {(both.ret_live - both.ret_bt).abs().max():.2e}')
only_bt = m[m._merge == 'left_only']; only_live = m[m._merge == 'right_only']
if len(only_bt):
    x = only_bt.merge(E[['mint', 'ret', 'why', 'secs']].rename(columns={'ret': 'live_ret', 'why': 'live_why', 'secs': 'live_secs'}), on='mint', how='left')
    print('   backtest rugs the tracker missed:'); print(x[['mint', 'name', 'ret_bt', 'secs_bt', 'why', 'live_ret', 'live_why', 'live_secs']].to_string(index=False))
if len(only_live):
    x = only_live.merge(L[['mint', 'ret', 'why', 'secs', 'name']], on='mint', how='left', suffixes=('', '_p'))
    print('   live rugs not in the backtest:'); print(x[['mint', 'ret_live', 'secs_live', 'name_p', 'ret', 'why', 'secs']].to_string(index=False))

# 2) every trigger exit
Lt = L[L.why.isin(['take profit', 'stop loss'])]
Ed = E[(E.t0 >= day0) & (E.t0 < day1)]
t = Lt.merge(Ed[['mint', 'ret', 'secs', 'why']], on='mint', how='left', suffixes=('', '_live'))
ok = t.ret_live.notna()
same = ok & ((t.ret - t.ret_live).abs() < 1e-9) & (t.secs == t.secs_live)
print(f'\n2) trigger exits (TP/SL) in the backtest {len(Lt)}: found by the tracker {ok.sum()} ({ok.mean()*100:.2f}%), same ret+secs {same.sum()} '
      f'({same.mean()*100:.2f}%); tracker triggers that the backtest calls a time exit: {(~Ed.mint.isin(Lt.mint) & Ed.mint.isin(L.mint)).sum()}')

# 3) keys
F = pd.read_parquet('/root/aiden-bot/research/rugmem/feats.parquet', columns=['mint', 'day', 'recreated', 'k_nm', 'k_sy', 'nm_since_rug', 'sy_since_rug', 'ret'])
F = F[(F.day == day) & ~F.recreated]
k = F.merge(D[['mint', 'k_nm', 'k_sy', 'blocked', 'by', 'by_name', 'ago_s']], on='mint', how='inner', suffixes=('_bt', '_live'))
print(f'\n3) folded keys on {len(k)} launches: name equal {(k.k_nm_bt == k.k_nm_live).mean()*100:.3f}%, symbol equal {(k.k_sy_bt == k.k_sy_live).mean()*100:.3f}%')

# 4) C10 on every launch
k['c10_bt'] = ((k.nm_since_rug <= W) | (k.sy_since_rug <= W)).to_numpy()
cm = pd.crosstab(k.c10_bt, k.blocked, rownames=['backtest C10 skip'], colnames=['live rug memory skip'])
agree = (k.c10_bt == k.blocked).mean()
print(f'\n4a) C10 on all {len(k)} launches of the day: agreement {agree*100:.3f}%'); print(cm.to_string())
dis = k[k.c10_bt != k.blocked]
if len(dis):
    print('   disagreements:'); print(dis[['mint', 'k_nm_bt', 'k_sy_bt', 'nm_since_rug', 'sy_since_rug', 'blocked', 'by_name', 'ago_s']].to_string(index=False))
P = pd.read_parquet('/root/aiden-bot/research/rugmem/picks_all.parquet')
P = P[P.day == day]
rows = []
for seed, g in P.groupby('seed'):
    base = g[g.option == 'base']; c10 = g[g.option == 'base+C10']
    sk = set(base.mint) - set(c10.mint)
    live_sk = set(D[D.mint.isin(base.mint) & D.blocked].mint)
    rows.append(dict(seed=seed, base_picks=len(base), c10_skips=len(sk), live_skips=len(live_sk), both=len(sk & live_sk),
                     only_backtest=len(sk - live_sk), only_live=len(live_sk - sk),
                     agreement=f'{(len(base) - len(sk ^ live_sk)) / len(base) * 100:.2f}%'))
print('\n4b) fp picks (picks_all.parquet, base vs base+C10) on the day:'); print(pd.DataFrame(rows).to_string(index=False))
