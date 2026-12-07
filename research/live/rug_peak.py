"""Aiden's question: do factory rugs now dump at a lower market cap (~50 SOL) than before (~80 SOL)?
For every rug launch (ret < -0.4) 24 Nov -> 2 Dec 00h from pipeline-fac/cache (rt = rug trades, labels = factory/other):
 mcap (SOL) = vsr/vtr * 1e6 (pump.fun supply 1e9 x 6 decimals; start ~28 SOL).
 peak = highest mcap from create up to the dump slot (first slot after rel 2 with price <= 0.8 x slot-2 price, t <= 120 s),
 dump_mcap = mcap just before the dump slot, t_dump = seconds after create.
Also: how many rugs dump BEFORE our slot-2 entry (peak reached at rel <= 2 and crash in slot 3-5)."""
import glob, numpy as np, pandas as pd
C = '/root/aiden-bot/pipeline-fac/cache'
L = pd.read_parquet(f'{C}/labels.parquet', columns=['mid', 'mint', 'ts', 'day', 'ret', 'rug', 'lab', 'fac'])
L = L[(L.day >= '2026-11-20')]
files = [f for f in sorted(glob.glob(f'{C}/rt/*.parquet')) if f.split('/')[-1][:10] >= '2026-11-20']
R = pd.concat([pd.read_parquet(f, columns=['mid', 'slot', 'rel', 'is_buy', 'sol', 'ets', 'vsr', 'vtr', 'recv_us']) for f in files], ignore_index=True)
R['mid'] = R.mid.astype(np.int64)
R = R.merge(L[['mid', 'ts', 'day', 'lab', 'ret']], on='mid')
R['mc'] = R.vsr.astype(float) / R.vtr.astype(float) * 1e6
R['t'] = R.ets - R.ts
R = R.sort_values(['mid', 'slot', 'recv_us']).reset_index(drop=True)
rows = []
for mid, g in R.groupby('mid', sort=False):
    rel = g.rel.to_numpy(); mc = g.mc.to_numpy(); t = g.t.to_numpy()
    pre = rel <= 2
    if not pre.any(): continue
    pe = mc[pre][-1]
    post = (rel > 2) & (t <= 120)
    k = np.nonzero(post & (mc <= 0.8 * pe))[0]
    if not len(k): continue
    i = k[0]
    rows.append(dict(mid=mid, day=g.day.iloc[0], lab=g.lab.iloc[0], entry_mc=pe, peak_mc=mc[:i].max(), dump_mc=mc[i - 1],
                     t_dump=t[i], rel_dump=rel[i], peak_rel=rel[:i][mc[:i].argmax()]))
D = pd.DataFrame(rows)
D.to_parquet('/root/aiden-bot/research/live/rug_peak.parquet')
q = lambda s: f"{s.median():5.0f} ({s.quantile(.25):4.0f}-{s.quantile(.75):4.0f})"
print('mcap in SOL; median (p25-p75). factory rugs only')
print('day    rugs  mcap@slot2     peak before dump   mcap just before dump  dump after s  peak<=60  peak60-70 70-90  >90')
for d, g in D[D.lab == 'factory'].groupby('day'):
    p = g.peak_mc
    print(d, f"{len(g):4d}", q(g.entry_mc), '  ', q(p), '    ', q(g.dump_mc), f"     {g.t_dump.median():5.1f}   ",
          f"{(p<=60).mean()*100:4.0f}%   {((p>60)&(p<=70)).mean()*100:4.0f}%  {((p>70)&(p<=90)).mean()*100:4.0f}% {(p>90).mean()*100:4.0f}%")
print('\nother (non-factory) rugs, for comparison:')
for d, g in D[D.lab != 'factory'].groupby('day'):
    print(d, f"{len(g):4d}", q(g.entry_mc), '  ', q(g.peak_mc), '    ', q(g.dump_mc), f"     {g.t_dump.median():5.1f}")
