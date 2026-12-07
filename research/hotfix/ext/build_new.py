"""NEW 'bait' inputs for F1 (V1), all CAUSAL: known at the end of slot 1 (decision time td = ts + 1).
Designed AFTER looking at 2 Dec (creator buys of round 3.5/10/20 SOL incl. fee, single big buyer) -> 2 Dec is not clean.

Sources: launch tables (dev_sol, creator, ret, secs, gap) + cache/x/tr_*.parquet (every rel <= 1 TradeEvent: user, sol, is_buy).
Per launch, from slot 0-1 BUYS (per wallet totals; creator = launch table creator):
  nb_dev_share     dev_sol / (dev_sol + others' slot 0-1 buy SOL)
  nb_dev_rnd       creator buy is a round amount INCL. the 1.25% fee: |dev*1.0125 - k*0.5| / (k*0.5) < 0.3% (dev >= 0.9)
  nb_dev_rndraw    creator buy is a round amount as is (multiple of 0.5, < 0.3%, dev >= 0.9)
  nb_top_share     largest single wallet's share of slot 0-1 buy SOL (creator included)
  nb_hhi           sum of squared wallet shares (creator included)
  nb_top_nc_sol    largest NON-creator wallet's slot 0-1 buy SOL
  nb_top_nc_share  its share of the non-creator buy SOL
  nb_nc_ge1        non-creator wallets with >= 1 SOL
  nb_big1          single-big-buyer flag: top non-creator wallet >= 10 SOL and >= 60% of non-creator SOL
  nb_rnd_nc        non-creator buy trades >= 0.9 SOL that are round incl. fee
  nb_n_w           distinct buyer wallets incl. creator
Amount memory (rug visible at its exit ts + 2 + secs, other results at ts + 150, gap never), key = exact amount (3 dp):
  dv_*  key = dev_sol (>= 0.5 SOL): dv_n60, dv_n6h (earlier same-amount launches), dv_rug6h (rugs visible before td),
        dv_rugsh6h (rugs / visible results, n >= 3 else NaN), dv_since_rug (minutes since the last visible rug, <= 6 h)
  tb_*  key = largest single non-creator buy TRADE (>= 2 SOL): tb_n6h, tb_rugsh6h
-> cache/newfeats.parquet (mint + inputs; one row per first-seen mint)
"""
import glob, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/hotfix/ext/fac'); from facenv import CACHE, LFILES  # noqa: E402
S = CACHE
t0 = time.time()
def log(m): print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint'])
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'creator', 'dev_sol', 'ret', 'secs', 'gap', 'day']) for f in LFILES],
              ignore_index=True).drop_duplicates('mint', keep='first')
L = L.merge(T, on='mint', validate='1:1').sort_values('mid').reset_index(drop=True)
assert (L.mid.to_numpy() == np.arange(len(L))).all()
n = len(L); log(f'launches {n}')
TR = pd.concat([d for d in (pd.read_parquet(f, columns=['mid', 'sig', 'ei', 'is_buy', 'sol', 'user'])
                            for f in sorted(glob.glob(f'{S}/x/tr_*.parquet'))) if len(d)], ignore_index=True)
TR['mid'] = TR.mid.astype(np.int64); TR = TR.drop_duplicates(['sig', 'ei'])
TR = TR[(TR.is_buy == 1) & (TR.mid < n)]
cr = L.creator.to_numpy(object); TR['iscr'] = TR.user.to_numpy(object) == cr[TR.mid.to_numpy()]
log(f'slot 0-1 buys {len(TR)}')

def rnd(a, fee):
    v = a * fee; k = np.maximum(np.round(v / 0.5), 1) * 0.5
    return (a >= 0.9) & (np.abs(v - k) / k < 0.003)

F = pd.DataFrame(index=pd.Index(np.arange(n), name='mid'))
dev = L.dev_sol.fillna(0).to_numpy(float)
per = TR.groupby(['mid', 'user'], sort=False).agg(sol=('sol', 'sum'), iscr=('iscr', 'max')).reset_index()
tot = per.groupby('mid').sol.sum()
per['sh'] = per.sol / per.mid.map(tot)
F['nb_top_share'] = per.groupby('mid').sh.max()
F['nb_hhi'] = (per.sh ** 2).groupby(per.mid).sum()
F['nb_n_w'] = per.groupby('mid').size()
nc = per[~per.iscr]
nct = nc.groupby('mid').sol.sum()
F['nb_top_nc_sol'] = nc.groupby('mid').sol.max()
F['nb_top_nc_share'] = F.nb_top_nc_sol / nct.reindex(F.index)
F['nb_nc_ge1'] = nc[nc.sol >= 1].groupby('mid').size()
F.loc[F.nb_n_w.notna(), 'nb_nc_ge1'] = F.nb_nc_ge1.fillna(0)
F['nb_big1'] = ((F.nb_top_nc_sol >= 10) & (F.nb_top_nc_share >= 0.6)).astype(float)
TRn = TR[~TR.iscr]
F['nb_rnd_nc'] = pd.Series(rnd(TRn.sol.to_numpy(float), 1.0125).astype(float), index=TRn.index).groupby(TRn.mid.to_numpy()).sum()
F.loc[F.nb_n_w.notna(), 'nb_rnd_nc'] = F.nb_rnd_nc.fillna(0)
tb_trade = TRn.groupby('mid').sol.max()
oth = nct.reindex(F.index).fillna(0).to_numpy()
F['nb_dev_share'] = np.where(dev + oth > 0, dev / np.maximum(dev + oth, 1e-12), np.nan)
F['nb_dev_rnd'] = rnd(dev, 1.0125).astype(float)
F['nb_dev_rndraw'] = rnd(dev, 1.0).astype(float)
log('wallet inputs done')

ts = L.ts.to_numpy(np.int64).astype(float); secs = L.secs.fillna(0).to_numpy(float); ret = L.ret.to_numpy(float)
gap = L.gap.fillna(False).to_numpy(bool)
isrug = (ret < -0.4) & ~gap & ~np.isnan(ret)
vis_rug = np.where(isrug, ts + 2 + secs, np.inf)
vis_res = np.where(gap | np.isnan(ret), np.inf, np.where(isrug, ts + 2 + secs, ts + 150.0))

def amt_mem(key, p, full=True):
    o = {f'{p}_n6h': np.full(n, np.nan), f'{p}_rugsh6h': np.full(n, np.nan)}
    if full:
        for c in ('n60', 'rug6h', 'since_rug'): o[f'{p}_{c}'] = np.full(n, np.nan)
    has = ~np.isnan(key)
    for c in o:
        if not c.endswith(('rugsh6h', 'since_rug')): o[c][has] = 0.0
    idx = np.nonzero(has)[0]
    idx = idx[np.lexsort((idx, ts[idx], key[idx]))]
    br = np.nonzero(np.diff(key[idx]) != 0)[0] + 1
    for ix in np.split(idx, br):
        if len(ix) < 2: continue
        t = ts[ix]; vr = vis_rug[ix]; vs = vis_res[ix]
        for a in range(1, len(ix)):
            i = ix[a]; ti = t[a]; td = ti + 1
            lo = np.searchsorted(t, ti - 21600, 'left')
            pt = t[lo:a]; pvr = vr[lo:a]; pvs = vs[lo:a]
            o[f'{p}_n6h'][i] = len(pt)
            nr = (pvr < td).sum(); nres = (pvs < td).sum()
            if nres >= 3: o[f'{p}_rugsh6h'][i] = nr / nres
            if full:
                o[f'{p}_n60'][i] = (pt >= ti - 3600).sum(); o[f'{p}_rug6h'][i] = nr
                v = pvr[pvr < td]
                if len(v): o[f'{p}_since_rug'][i] = (td - v.max()) / 60.0
    return o

kd = np.where(dev >= 0.5, np.round(dev, 3), np.nan)
F = F.join(pd.DataFrame(amt_mem(kd, 'dv'), index=F.index)); log('dev amount memory done')
tbv = tb_trade.reindex(F.index).to_numpy(float)
kt = np.where(tbv >= 2, np.round(tbv, 3), np.nan)
F = F.join(pd.DataFrame(amt_mem(kt, 'tb', full=False), index=F.index)); log('top-buy amount memory done')
F.insert(0, 'mint', L.mint.to_numpy()); F['day'] = L.day.to_numpy()
F.reset_index().to_parquet(f'{S}/newfeats.parquet')
log(f'wrote newfeats {F.shape}')
d = F[F.day >= '2026-11-20']
print(d.groupby('day')[['nb_dev_rnd', 'nb_big1']].mean().round(4).to_string())
print(d.describe().T.round(3).to_string())
