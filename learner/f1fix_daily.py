"""Nightly F1FIX ('V1F') model for the LIVE bot aiden-live (F1FIX_MODEL=1; logged only while 0). research/f1fix, variant V1F.

    python learner/f1fix_daily.py [--last YYYY-MM-DD] [--out DIR | --install] [--force] [--no-wait] [--score-day D --score-out F]

V1F = F1's inputs (fp's 81 in models/meta.json order + the 16 FAST name-memory inputs) + 18 NEW 'bait' inputs
(research/f1fix/build_new.py, verbatim below) + the factory detector's 31 feats2 inputs (fw_/pr_/mk_/nmf_/syf_/mb_/payer),
146 inputs. Training exactly as research/f1fix/wf.py: trading day D = LAST + 1, rows = launch tables (first copy of a
mint, re-created mints dropped, no gap, ret not NaN), trained on days < LAST, y = clip(ret, -1, 1), daily.py PARAMS,
300 rounds, seed 1, num_threads 1 (the research's NT=1); cutoff = q98 of the model's scores on LAST's rows, cutoff_q99 = q99.

Inputs come from the factory pipeline's durable cache pipeline-fac/cache (read-only here; written by learner/fac_daily.py,
pm2 aiden-fac): feats.parquet (FAST), feats2.parquet (F2), targets.parquet + x/tr_*.parquet (slot 0-1 TradeEvents for NEW).
So this runs after aiden-fac (waits until models-live/fac.json holds LAST's factory model).
Writes OUT/f1fix.txt then OUT/f1fix.json (features, cutoff, cutoff_q99, model_day = LAST, trading_day, sha256), tmp +
rename, json last: aiden-live hot-reloads f1fix.json. Never touches f1.* / fac.* / rug.*.
Nightly (pm2 app aiden-f1fix, NOT started yet: see research/f1fix/DEPLOY.md): learner/f1fix_daily.sh.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = f'{ROOT}/pipeline-fac/cache'
FIRST_DAY = '2026-10-09'
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=1)
ROUNDS = 300
SEED = 1
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
NEW = ['nb_dev_share', 'nb_dev_rnd', 'nb_dev_rndraw', 'nb_top_share', 'nb_hhi', 'nb_top_nc_sol', 'nb_top_nc_share', 'nb_nc_ge1',
       'nb_big1', 'nb_rnd_nc', 'nb_n_w', 'dv_n60', 'dv_n6h', 'dv_rug6h', 'dv_rugsh6h', 'dv_since_rug', 'tb_n6h', 'tb_rugsh6h']
F2 = ['mk_fac15', 'mk_rug15', 'mk_fac60', 'mk_rug60', 'mk_facn60', 'nmf_n60', 'nmf_since', 'syf_n60', 'syf_since', 'mb_wallets',
      'mb_ntx', 'mb_wallet_share', 'mb_sol_share', 'mb_outer_id', 'mb_outer_fac6h', 'mb_outer_n6h', 'fw_known', 'fw_frugs',
      'fw_with_frug', 'fw_frugshare', 'fw_orugshare', 'pr_npairs', 'pr_seen', 'pr_seen_share', 'pr_max', 'pr_fac', 'pr_fac_share',
      'pr_fac_max', 'pr_wal_share', 'pr_fac_wal_share', 'x_payer_is_creator']
T0 = time.time()


def log(msg: str) -> None:
    me = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")} {time.time() - T0:5.0f}s] {msg} [peak RSS {me:.2f} GB]', flush=True)


def day_add(d: str, n: int) -> str:
    return (dt.date.fromisoformat(d) + dt.timedelta(days=n)).isoformat()


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---- research/f1fix/build_new.py (verbatim logic; S = the cache, LFILES = the launch tables the cache's targets cover) ----
def rnd(a, fee):
    v = a * fee; k = np.maximum(np.round(v / 0.5), 1) * 0.5
    return (a >= 0.9) & (np.abs(v - k) / k < 0.003)


def build_new(S: str, LFILES: list) -> pd.DataFrame:
    T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint'])
    L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'creator', 'dev_sol', 'ret', 'secs', 'gap', 'day']) for f in LFILES],
                  ignore_index=True).drop_duplicates('mint', keep='first')
    L = L.merge(T, on='mint', validate='1:1').sort_values('mid').reset_index(drop=True)
    assert (L.mid.to_numpy() == np.arange(len(L))).all()
    n = len(L); log(f'new inputs: launches {n}')
    TR = pd.concat([d for d in (pd.read_parquet(f, columns=['mid', 'sig', 'ei', 'is_buy', 'sol', 'user'])
                                for f in sorted(glob.glob(f'{S}/x/tr_*.parquet'))) if len(d)], ignore_index=True)
    TR['mid'] = TR.mid.astype(np.int64); TR = TR.drop_duplicates(['sig', 'ei'])
    TR = TR[(TR.is_buy == 1) & (TR.mid < n)]
    cr = L.creator.to_numpy(object); TR['iscr'] = TR.user.to_numpy(object) == cr[TR.mid.to_numpy()]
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
    F = F.join(pd.DataFrame(amt_mem(kd, 'dv'), index=F.index))
    tbv = tb_trade.reindex(F.index).to_numpy(float)
    kt = np.where(tbv >= 2, np.round(tbv, 3), np.nan)
    F = F.join(pd.DataFrame(amt_mem(kt, 'tb', full=False), index=F.index))
    F.insert(0, 'mint', L.mint.to_numpy()); F['day'] = L.day.to_numpy()
    log('new inputs done')
    return F.reset_index()


# ---- research/f1fix/prep_x.py rows + columns ----------------------------------------------------------------------------
def matrix(S: str, LFILES: list, FP: list, NF: pd.DataFrame):
    X = pd.read_parquet(f'{S}/feats.parquet', columns=['mint', 'recreated'] + FAST)
    X = X[~X.recreated].drop(columns='recreated').set_index('mint')
    N = NF.drop(columns=['mid', 'day']).set_index('mint')
    F2df = pd.read_parquet(f'{S}/feats2.parquet').drop(columns=['mid']).drop_duplicates('mint').set_index('mint')
    assert list(F2df.columns) == F2, list(F2df.columns)
    parts, meta = [], []
    for f in LFILES:
        d = pd.read_parquet(f, columns=['mint', 'day', 'ts', 'gap', 'ret', 'secs'] + FP)
        meta.append(d[['mint', 'day', 'ts', 'gap', 'ret']]); parts.append(d)
    M = pd.concat(meta, ignore_index=True)
    dup = M.mint.duplicated(keep='first'); recre = (M.mint.duplicated(keep=False) & ~dup).to_numpy()
    ok_all = (~dup).to_numpy() & ~recre & ~M.gap.fillna(False).astype(bool).to_numpy() & M.ret.notna().to_numpy()
    rows = []; off = 0
    for d in parts:
        n = len(d); okp = ok_all[off:off + n]; off += n
        d = d[okp]
        A = pd.concat([d[FP].reset_index(drop=True), X.reindex(d.mint).reset_index(drop=True),
                       N.reindex(d.mint).reset_index(drop=True), F2df.reindex(d.mint).reset_index(drop=True)], axis=1)
        assert A[FAST[0]].notna().all() and A['nb_dev_rnd'].notna().all()
        rows.append(A[FP + FAST + NEW + F2].to_numpy(np.float64))
    Xm = np.vstack(rows)
    Mk = M[ok_all].reset_index(drop=True).drop(columns='gap')
    return Xm, Mk


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--last')
    ap.add_argument('--out')
    ap.add_argument('--install', action='store_true', help='write into models-live/ (aiden-live hot-reloads f1fix.json)')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-wait', action='store_true', help="don't wait for aiden-fac's factory model of LAST")
    ap.add_argument('--wait-hours', type=float, default=5.0)
    ap.add_argument('--cache', default=CACHE)
    ap.add_argument('--score-day', help='parity: also score this day (its launch table must be in the cache) ...')
    ap.add_argument('--score-out', help='... into this parquet (mint, day, s, cut, cut99)')
    ap.add_argument('--matrix-out', help='parity: write the 146 inputs of --score-day / LAST rows here (parquet)')
    a = ap.parse_args()
    import lightgbm as lgb
    now = dt.datetime.now(dt.timezone.utc)
    if a.last is None and (now.hour == 23 or (now.hour == 0 and now.minute < 45)):
        wake = (now + dt.timedelta(hours=2)).replace(hour=0, minute=50, second=0, microsecond=0)
        log(f'waiting until {wake.isoformat()} (pump-feed day not complete yet)')
        time.sleep(max(0, (wake - now).total_seconds()))
        now = dt.datetime.now(dt.timezone.utc)
    last = a.last or (now.date() - dt.timedelta(days=1)).isoformat()
    out = a.out or (f'{ROOT}/models-live' if a.install else None)
    if out is None:
        raise SystemExit('--out DIR or --install')
    os.makedirs(out, exist_ok=True)
    try:
        cur = json.load(open(f'{out}/f1fix.json'))
    except Exception:
        cur = {}
    if not a.force and cur.get('model_day') == last:
        log(f'{out} already holds the F1FIX model of {last} (trading day {day_add(last, 1)}): nothing to do')
        return 0
    if not a.no_wait:
        t1 = time.time(); said = False
        while True:
            try:
                md = json.load(open(f'{ROOT}/models-live/fac.json')).get('model_day')
            except Exception:
                md = None
            if md == last:
                break
            if not said:
                log(f'waiting for the factory model of {last} (aiden-fac; models-live/fac.json model_day {md})'); said = True
            if time.time() - t1 > a.wait_hours * 3600:
                raise SystemExit(f'no factory model of {last} within {a.wait_hours} h: no F1FIX model (aiden-live keeps the old one)')
            time.sleep(30)
        time.sleep(5)
    S = a.cache
    T = pd.read_parquet(f'{S}/targets.parquet', columns=['day'])
    cache_last = str(T.day.max()); del T
    if cache_last < last:
        raise SystemExit(f'the factory cache {S} covers only days <= {cache_last} (< LAST {last}): run learner/fac_daily.py first')
    LFILES = sorted(f for f in glob.glob(f'{ROOT}/pipeline/launches/*.parquet') if FIRST_DAY <= os.path.basename(f)[:10] <= cache_last)
    FP = json.load(open(f'{ROOT}/models/meta.json'))['models']['fp']['features']
    assert len(FP) == 81
    fs = FP + FAST + NEW + F2
    NF = build_new(S, LFILES)
    Xm, Mk = matrix(S, LFILES, FP, NF)
    del NF
    day = Mk.day.to_numpy(); ret = Mk.ret.to_numpy(np.float64); y = np.clip(ret, -1, 1)
    log(f'matrix {Xm.shape}, days {day.min()}..{day.max()}')
    itr = np.nonzero(day < last)[0]; icu = np.nonzero(day == last)[0]
    if len(icu) < 1000:
        raise SystemExit(f'too few launches on {last} ({len(icu)}): not exporting')
    ds = lgb.Dataset(Xm[itr], y[itr], feature_name=fs, free_raw_data=True)
    m = lgb.train({**PARAMS, 'seed': SEED}, ds, num_boost_round=ROUNDS); del ds
    pc = m.predict(Xm[icu])
    cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
    log(f'trained on {len(itr)} rows ({day[itr].min()}..{day[itr].max()}): cutoff q98 {cut:.6f}, q99 {cut99:.6f}, picks on {last} {(pc >= cut).sum()}')
    if a.score_day:
        ite = np.nonzero(day == a.score_day)[0]
        pt = m.predict(Xm[ite])
        pd.DataFrame({'mint': Mk.mint.to_numpy()[ite], 'day': a.score_day, 's': pt, 'cut': cut, 'cut99': cut99}).to_parquet(a.score_out)
        log(f'scored {a.score_day}: {len(ite)} rows -> {a.score_out}')
        if a.matrix_out:
            P = pd.DataFrame(Xm[ite], columns=fs); P.insert(0, 'mint', Mk.mint.to_numpy()[ite]); P.to_parquet(a.matrix_out)
    m.save_model(f'{out}/f1fix.txt.tmp')
    assert m.feature_name() == fs
    sha = sha256(f'{out}/f1fix.txt.tmp')
    meta = dict(model='f1fix', variant='V1F', file='f1fix.txt', sha256=sha, features=fs, n_features=len(fs), model_day=last,
                trading_day=day_add(last, 1), cutoff=cut, cutoff_q99=cut99, quantile=0.98, score_mean=float(pc.mean()),
                train_days=[str(day[itr].min()), str(day[itr].max())], train_rows=int(len(itr)), cutoff_rows=int(len(icu)),
                params={**PARAMS, 'seed': SEED, 'num_boost_round': ROUNDS}, cache=S, cache_last=cache_last,
                research='research/f1fix wf.py V1F (build_new.py + prep_x.py); learner/f1fix_daily.py',
                exported_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
    os.replace(f'{out}/f1fix.txt.tmp', f'{out}/f1fix.txt')
    with open(f'{out}/f1fix.json.tmp', 'w') as f:
        json.dump(meta, f, indent=1)
    os.replace(f'{out}/f1fix.json.tmp', f'{out}/f1fix.json')
    log(f'wrote {out}/f1fix.txt + f1fix.json (model_day {last}, trading day {day_add(last, 1)})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
