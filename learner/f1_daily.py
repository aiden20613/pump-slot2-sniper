"""Nightly F1 learner for the LIVE bot aiden-live (separate from learner/daily.py: the paper pipeline is untouched).

    python learner/f1_daily.py [--last YYYY-MM-DD] [--out DIR] [--install] [--force] [--fast-out FILE] [--no-wait]

F1 = fp's 81 inputs (models/meta.json models.fp.features, in that order) + 16 FAST rug-memory inputs
     [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
exactly as backtested in research/rugmem (build.py makes the inputs, wf.py trains):
  per folded key (nm = folded name, sy = folded symbol; build.py `fold`), at decision time td = ts + 1, over the
  earlier same-key launches (sorted by (ts, output order); gap launches count) with ts in [ts - 6 h, ts]:
    K_n10/30/60      those with ts >= ts - w
    K_rug10/30/60    of those, rugs (ret < -0.4, not gap) visible at ts_j + 2 + secs_j < td
    K_rugsh60        K_rug60 / the 60-min launches whose result is visible (rug at its exit, else ts_j + 150; gap
                     launches never reveal), NaN if none
    K_since_rug      (td - the latest visible rug's visible time) / 60 over the 6 h launches, NaN if none
  empty keys and a key's first launch: counts 0, rugsh60 / since_rug NaN.
Training as daily.py's fp: LAST = the newest complete UTC day (trading day = LAST + 1); trained on days < LAST
(gap / re-created later / NaN ret excluded, first copy of a mint kept), y = clip(ret, -1, 1), daily.py PARAMS, seed 1,
300 rounds; cutoff = 98th percentile of the model's scores over LAST's launches (same exclusions), cutoff_q99 = 99th.

Writes OUT/f1.txt (LightGBM text model) then OUT/f1.json (features, cutoff, cutoff_q99, model_day = LAST, trading_day,
train rows, sha256 of f1.txt), each tmp + rename, json last: aiden-live (LIVE_MODEL=f1) hot-reloads them when f1.json
changes. Default OUT: models-live/ (only with --install; otherwise --out is required).

Nightly (pm2 app aiden-f1, cron 18:42 server time): waits until 00:40 UTC (DST) and then until the paper export of LAST
is done (models/meta.json last_day == LAST, pipeline/launches/LAST.parquet present, no learner/daily.py running).
Reads only pipeline/launches/*.parquet and models/meta.json (never writes there).
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import unicodedata

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PL = f'{ROOT}/pipeline'
FIRST_DAY = '2026-10-09'
# learner/daily.py PARAMS / ROUNDS / seed (the production fp)
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=4)
ROUNDS = 300
SEED = 1
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]


def log(msg: str) -> None:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg} [peak RSS {peak:.2f} GB]', flush=True)


# ---- research/rugmem/build.py, verbatim (fold + fast_mem) ----
CONF = {  # Cyrillic / Greek / other look-alikes -> Latin
    'а': 'a', 'в': 'b', 'е': 'e', 'ё': 'e', 'к': 'k', 'м': 'm', 'н': 'h', 'о': 'o', 'р': 'p', 'с': 'c', 'т': 't', 'у': 'y',
    'х': 'x', 'ѕ': 's', 'і': 'i', 'ї': 'i', 'ј': 'j', 'ԁ': 'd', 'ԛ': 'q', 'ԝ': 'w', 'ү': 'y', 'һ': 'h', 'ɡ': 'g', 'ӏ': 'l',
    'α': 'a', 'β': 'b', 'ε': 'e', 'η': 'n', 'ι': 'i', 'κ': 'k', 'ν': 'v', 'ο': 'o', 'ρ': 'p', 'τ': 't', 'υ': 'u', 'χ': 'x',
    'γ': 'y', 'μ': 'u', 'ω': 'w', 'ѵ': 'v', 'ɑ': 'a', 'ı': 'i', 'ȷ': 'j', 'ʀ': 'r', 'ᴀ': 'a', 'ʙ': 'b', 'ᴄ': 'c', 'ᴅ': 'd',
    'ᴇ': 'e', 'ɢ': 'g', 'ʜ': 'h', 'ɪ': 'i', 'ᴊ': 'j', 'ᴋ': 'k', 'ʟ': 'l', 'ᴍ': 'm', 'ɴ': 'n', 'ᴏ': 'o', 'ᴘ': 'p', 'ꜱ': 's',
    'ᴛ': 't', 'ᴜ': 'u', 'ᴠ': 'v', 'ᴡ': 'w', 'ʏ': 'y', 'ᴢ': 'z', 'ø': 'o', 'ł': 'l', 'đ': 'd', 'ð': 'd', 'þ': 'p', 'ß': 'ss',
    'æ': 'ae', 'œ': 'oe', '０': '0'}


def fold(s):
    if s is None: return ''
    s = unicodedata.normalize('NFKC', str(s)).lower()
    s = ''.join(CONF.get(c, c) for c in s)
    s = ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))
    s = ''.join(CONF.get(c, c) for c in s)
    return ''.join(c for c in s if c.isalnum())


def fast_inputs(D: pd.DataFrame) -> pd.DataFrame:
    """build.py's fast_mem on D (rows in the launch tables' output order, every row incl. re-created copies)."""
    n = len(D)
    ts = D.ts.to_numpy(np.int64); secs = D.secs.fillna(0).to_numpy(float); ret = D.ret.to_numpy(float)
    gap = D.gap.fillna(False).to_numpy(bool)
    isrug = (ret < -0.4) & ~gap & ~np.isnan(ret)
    vis_rug = np.where(isrug, ts + 2 + secs, np.inf)
    vis_res = np.where(gap | np.isnan(ret), np.inf, np.where(isrug, ts + 2 + secs, ts + 150.0))
    out = {}
    for key, p in (('k_nm', 'nm'), ('k_sy', 'sy')):
        o = {f'{p}_{c}': np.zeros(n) for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60')}
        o[f'{p}_rugsh60'] = np.full(n, np.nan); o[f'{p}_since_rug'] = np.full(n, np.nan)
        k = D[key].to_numpy(object)
        g = pd.Series(np.arange(n)).groupby(k)
        for kk, ix in g.groups.items():
            if kk == '' or len(ix) < 2: continue
            ix = np.asarray(sorted(ix, key=lambda i: (ts[i], i)))
            t = ts[ix]; vr = vis_rug[ix]; vs = vis_res[ix]
            for a in range(1, len(ix)):
                i = ix[a]; ti = t[a]; td = ti + 1
                lo6 = np.searchsorted(t, ti - 21600, 'left')
                prev_t = t[lo6:a]; prev_vr = vr[lo6:a]; prev_vs = vs[lo6:a]
                for w in (10, 30, 60):
                    m = prev_t >= ti - w * 60
                    o[f'{p}_n{w}'][i] = m.sum()
                    o[f'{p}_rug{w}'][i] = (m & (prev_vr < td)).sum()
                m60 = prev_t >= ti - 3600
                nres = (m60 & (prev_vs < td)).sum()
                if nres: o[f'{p}_rugsh60'][i] = o[f'{p}_rug60'][i] / nres
                v = prev_vr[prev_vr < td]
                if len(v): o[f'{p}_since_rug'][i] = (td - v.max()) / 60.0
        out.update(o)
    return pd.DataFrame(out, index=D.index)[FAST]


# ---- the export -----------------------------------------------------------------------------------------------------
def day_add(d: str, n: int) -> str:
    return (dt.date.fromisoformat(d) + dt.timedelta(days=n)).isoformat()


def daily_running() -> bool:
    r = subprocess.run(['ps', '-eo', 'args'], capture_output=True, text=True).stdout
    return any('learner/daily.py' in l and 'f1_daily' not in l for l in r.splitlines())


def wait_export(last: str, max_h: float) -> None:
    t0 = time.time()
    said = False
    while True:
        try:
            ld = json.load(open(f'{ROOT}/models/meta.json')).get('last_day')
        except Exception:
            ld = None
        ok = ld == last and os.path.exists(f'{PL}/launches/{last}.parquet') and not daily_running()
        if ok:
            return
        if not said:
            log(f'waiting for the paper export of {last} (models/meta.json last_day {ld}, daily.py running {daily_running()})')
            said = True
        if time.time() - t0 > max_h * 3600:
            raise SystemExit(f'the export of {last} did not finish within {max_h} h: no F1 model (aiden-live keeps the old one)')
        time.sleep(30)


def load(last: str) -> pd.DataFrame:
    files = sorted(f for f in glob.glob(f'{PL}/launches/*.parquet')
                   if FIRST_DAY <= os.path.basename(f)[:10] <= last)
    fp = json.load(open(f'{ROOT}/models/meta.json'))['models']['fp']['features']
    cols = ['mint', 'ts', 'name', 'symbol', 'ret', 'secs', 'gap', 'day'] + fp
    D = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    return D, fp


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--last')
    ap.add_argument('--out')
    ap.add_argument('--install', action='store_true', help='write into models-live/ (aiden-live hot-reloads f1.json)')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--fast-out', help='also write the 16 inputs of every launch (mint, day, recreated, FAST) here')
    ap.add_argument('--no-wait', action='store_true', help="don't wait for the paper export")
    ap.add_argument('--wait-hours', type=float, default=4.0)
    a = ap.parse_args()
    import lightgbm as lgb
    t0 = time.time()
    now = dt.datetime.now(dt.timezone.utc)
    if a.last is None and (now.hour == 23 or (now.hour == 0 and now.minute < 35)):
        wake = (now + dt.timedelta(hours=2)).replace(hour=0, minute=40, second=0, microsecond=0)
        log(f'waiting until {wake.isoformat()} (pump-feed day not complete yet)')
        time.sleep(max(0, (wake - now).total_seconds()))
        now = dt.datetime.now(dt.timezone.utc)
    last = a.last or (now.date() - dt.timedelta(days=1)).isoformat()
    out = a.out or (f'{ROOT}/models-live' if a.install else None)
    if out is None:
        raise SystemExit('--out DIR or --install')
    os.makedirs(out, exist_ok=True)
    try:
        cur = json.load(open(f'{out}/f1.json'))
    except Exception:
        cur = {}
    if not a.force and cur.get('model_day') == last:
        log(f'{out} already holds the F1 model of {last} (trading day {day_add(last, 1)}): nothing to do')
        return 0
    if not a.no_wait:
        wait_export(last, a.wait_hours)
    if daily_running():
        raise SystemExit('learner/daily.py is running: not now')
    D, fp = load(last)
    assert len(fp) == 81 and D.day.max() == last, (len(fp), D.day.max())
    D['recreated'] = D.mint.duplicated(keep='first')
    D['k_nm'] = D.name.map(fold)
    D['k_sy'] = D.symbol.map(fold)
    log(f'LAST {last}: {len(D)} launch rows {D.day.min()}..{D.day.max()}; building the 16 fast inputs')
    F = fast_inputs(D)
    D = pd.concat([D, F], axis=1)
    log(f'fast inputs done ({time.time() - t0:.0f}s)')
    if a.fast_out:
        D[['mint', 'ts', 'day', 'recreated', 'k_nm', 'k_sy'] + FAST].to_parquet(a.fast_out + '.tmp')
        os.replace(a.fast_out + '.tmp', a.fast_out)
    # daily.py load_table + exclusions
    dup = D.recreated.to_numpy()
    recre = (D.mint.duplicated(keep=False) & ~D.recreated).to_numpy()
    D = D[~dup].reset_index(drop=True); recre = recre[~dup]
    D['y'] = D.ret.clip(-1, 1)
    ok = (~D.gap.fillna(False).to_numpy(bool)) & ~recre & D.ret.notna().to_numpy()
    fs = fp + FAST
    tr, cu = D[ok & (D.day < last).to_numpy()], D[ok & (D.day == last).to_numpy()]
    if len(cu) < 1000:
        raise SystemExit(f'too few launches on {last} ({len(cu)}): not exporting')
    log(f'train {len(tr)} rows ({tr.day.min()}..{tr.day.max()}), cutoff day {last}: {len(cu)} rows')
    m = lgb.train({**PARAMS, 'seed': SEED}, lgb.Dataset(tr[fs], tr.y), num_boost_round=ROUNDS)
    s = m.predict(cu[fs])
    cut, q99 = float(np.quantile(s, 0.98)), float(np.quantile(s, 0.99))
    log(f'trained ({time.time() - t0:.0f}s): cutoff q98 {cut:.6f}, q99 {q99:.6f}, picks on {last} {(s >= cut).sum()}')
    m.save_model(f'{out}/f1.txt.tmp')
    assert m.feature_name() == fs
    sha = sha256(f'{out}/f1.txt.tmp')
    meta = dict(model='f1', file='f1.txt', sha256=sha, features=fs, n_features=len(fs), model_day=last,
                trading_day=day_add(last, 1), cutoff=cut, cutoff_q99=q99, quantile=0.98, score_mean=float(s.mean()),
                train_days=[str(tr.day.min()), str(tr.day.max())], train_rows=int(len(tr)), cutoff_rows=int(len(cu)),
                params={**PARAMS, 'seed': SEED, 'num_boost_round': ROUNDS},
                research='research/rugmem build.py (fast inputs) + wf.py F1; learner/f1_daily.py',
                exported_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
    os.replace(f'{out}/f1.txt.tmp', f'{out}/f1.txt')
    with open(f'{out}/f1.json.tmp', 'w') as f:
        json.dump(meta, f, indent=1)
    os.replace(f'{out}/f1.json.tmp', f'{out}/f1.json')
    log(f'wrote {out}/f1.txt + f1.json (model_day {last}, trading day {day_add(last, 1)}) in {time.time() - t0:.0f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
