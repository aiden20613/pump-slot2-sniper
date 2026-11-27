"""Nightly rug-factory model for the LIVE bot aiden-live (RUG_MODEL veto), variant 'full' of research/rugmodel.

    python learner/rug_daily.py [--last YYYY-MM-DD] [--out DIR | --install] [--force] [--no-wait]
                                [--seen-until TS] [--feats-out FILE]

P(rug) of an F1 pick = LightGBM binary (research/rugmodel/train.py PARAMS, seed 1, 300 rounds) on 158 inputs:
  F1's 97 (fp's 81 + 16 fast) + s (F1 score) + margin (s - q98 cutoff) + 34 name-burst/creator + 25 factory-wallet
  inputs, computed exactly as research/rugmodel/build_rm.py (copied below, seed 1 only).
Training rows: seed-1 F1 candidates (walk-forward F1 score >= that day's q90, research wf_f1.py) of every day
  2026-10-30 .. LAST with a known result (not gap), label rug = ret < -0.4. The trading day is LAST + 1.
Inputs it needs, cached in pipeline-rug/ (seeded from the research scratch):
  scores/F1_s1_<D>.parquet  walk-forward F1 seed 1 (wf_f1.py: trained on days < D-1, cut = q98 of D-1, scores D)
  eb/<D>_<HH>.parquet       slot 0-1 TradeEvents of the launches (ebx.py: logsNotification lines only)
Writes OUT/rug_seen.bin (sorted little-endian u64 = first 8 bytes of every wallet that was a slot 0-1 buyer or
  creator of a launch with ts < seen_until: 'new wallet' inputs), OUT/rug.txt, then OUT/rug.json (features in order,
  threshold 0.3, model_day, sha256 of rug.txt and rug_seen.bin, seen_until), each tmp + rename, json last:
  aiden-live hot-reloads rug.txt/rug.json (rug_seen.bin is read at its start only).
Nightly (pm2 app aiden-rug, 18:47 server time): waits until models-live/f1.json holds LAST's F1 (aiden-f1 done).
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import glob
import gzip
import hashlib
import json
import os
import re
import struct
import sys
import time
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, f'{ROOT}/learner')
import f1_daily  # noqa: E402  (fold, fast_inputs: research/rugmem build.py verbatim)

PL = f'{ROOT}/pipeline'
CACHE = f'{ROOT}/pipeline-rug'
FRAMES = '/root/pump-feed/data/frames'
FAST = f1_daily.FAST
FIRST_RM = '2026-10-27'          # build_rm.py: launches from 27 Oct
FIRST_OOS = '2026-10-30'         # wf_f1.py FIRST_OOS
SEED = 1
THRESHOLD = 0.3
# research/rugmodel/train.py
PARAMS = dict(objective='binary', learning_rate=0.03, num_leaves=15, min_data_in_leaf=50, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2)
ROUNDS = 300
# research/rugmodel/wf_f1.py (num_threads 2 as the research series)
F1_PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
                 bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2)
BUR = ['nm_c1', 'nm_c5', 'nm_c10', 'nm_c30', 'nm_c60', 'nm_first_age', 'nm_v30', 'nm_vrug30', 'nm_vtp30', 'nm_vrugsh30',
       'nm_vret30', 'nm_v60', 'nm_vrug60', 'nm_vtp60', 'nm_vrugsh60', 'nm_vret60', 'nm_bait', 'nm_bait2', 'dev_same_nm60',
       'sy_c1', 'sy_c5', 'sy_c10', 'sy_c30', 'sy_c60', 'sy_first_age', 'sy_v30', 'sy_vrug30', 'sy_vtp30', 'sy_vrugsh30',
       'sy_vret30', 'nm_last_ret', 'nm_last_rug', 'nm_since_vis_rug', 'dev_same_any10']
WAL = ['fw_nm30', 'fw_nm60', 'fw_nm_sh60', 'fw_cr_in_nm60', 'fw_n', 'eb_n', 'fw_idle_n', 'fw_idle_sh', 'fw_new_n', 'fw_new_sh',
       'fw_act_med', 'fw_act_max', 'fw_w_vis60', 'fw_w_rug60', 'fw_w_rugsh60', 'fw_any_max', 'fw_any_maxsh', 'fw_any_n2',
       'fw_any_n3', 'fw_ov_vis', 'fw_ov_rug', 'fw_ov_rugsh', 'fw_ov_ret', 'fw_ov3_rug', 'fw_ov3_vis']


def log(msg: str) -> None:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    print(f'[{time.strftime("%Y-%m-%d %H:%M:%S")}] {msg} [peak RSS {peak:.2f} GB]', flush=True)


def day_add(d: str, n: int) -> str:
    return (dt.date.fromisoformat(d) + dt.timedelta(days=n)).isoformat()


def day_ts(d: str) -> int:
    return int(dt.datetime.fromisoformat(d).replace(tzinfo=dt.timezone.utc).timestamp())


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ---- research/rugmodel/ebx.py (slot 0-1 TradeEvents from relay logsNotification lines) -------------------------------
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
IDX = {c: i for i, c in enumerate(ALPH)}


def b58dec(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return n.to_bytes(32, 'big')


def b58enc(b):
    n = int.from_bytes(b, 'big'); out = bytearray()
    while n:
        n, r = divmod(n, 58); out.append(ALPH[r])
    pad = len(b) - len(b.lstrip(b'\0'))
    return (ALPH[0:1] * pad + bytes(reversed(out))).decode()


RE_PD = re.compile(rb'Program data: (vdt/007m[A-Za-z0-9+/]{36}[A-Za-z0-9+/=]*)')
RE_SLOT = re.compile(rb'"slot":(\d+)')
RE_SIG = re.compile(rb'"signature":"([1-9A-HJ-NP-Za-km-z]+)"')
RE_RECV = re.compile(rb'"recv_us":(\d+)')
KEYS = None


def eb_init(tf):
    global KEYS
    T = pd.read_parquet(tf)
    KEYS = {base64.b64encode(b58dec(m)[1:25]): (m, int(s)) for m, s in zip(T.mint, T.slot)}


def eb_work(args):
    f, out = args
    tag = os.path.basename(out)[:-8]
    rows = []; err = ''
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'logsNotification' not in line[:2000]: continue
                pds = RE_PD.findall(line)
                if not pds: continue
                hit = [(p, KEYS[p[12:44]]) for p in pds if p[12:44] in KEYS]
                if not hit: continue
                slot = int(RE_SLOT.search(line).group(1))
                hit = [(p, k) for p, k in hit if slot <= k[1] + 1]
                if not hit: continue
                sig = RE_SIG.search(line).group(1).decode(); recv = int(RE_RECV.search(line).group(1))
                for ei, (p, (m, cs)) in enumerate(hit):
                    d = base64.b64decode(p + b'=' * (-len(p) % 4))
                    if b58enc(d[8:40]) != m: continue
                    sol, tok = struct.unpack_from('<QQ', d, 40)
                    user = b58enc(d[57:89]); tsv = struct.unpack_from('<q', d, 89)[0]
                    rows.append((m, slot, slot - cs, recv, sig, ei, d[56], sol / 1e9, user, tsv))
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:100]
    D = pd.DataFrame(rows, columns=['mint', 'slot', 'rel', 'recv_us', 'sig', 'ei', 'is_buy', 'sol', 'user', 'ets'])
    D['file'] = tag
    D.to_parquet(out + '.tmp'); os.replace(out + '.tmp', out)
    json.dump({'rows': len(D), 'err': err}, open(out[:-8] + '.json', 'w'))
    return tag, len(D), err


def ensure_eb(last: str, launches: pd.DataFrame) -> None:
    """Decode the relay hours of LAST (+ LAST+1 relay-00) that the cache doesn't hold yet (or held only truncated)."""
    os.makedirs(f'{CACHE}/eb', exist_ok=True)
    todo = []
    for d, hours in ((last, range(24)), (day_add(last, 1), [0])):
        for h in hours:
            f = f'{FRAMES}/{d}/relay-{h:02d}.ndjson.gz'
            out = f'{CACHE}/eb/{d}_{h:02d}.parquet'
            if not os.path.exists(f):
                continue
            if os.path.exists(out):
                try:
                    err = json.load(open(out[:-8] + '.json')).get('err', '')
                except Exception:
                    err = 'no json'
                if not err:
                    continue
                if time.time() - os.path.getmtime(f) < 600:
                    continue              # still being written: keep the old decode for now
            todo.append((f, out))
    if not todo:
        return
    tf = f'{CACHE}/targets.parquet'
    T = launches[launches.day.isin([day_add(last, -1), last])][['mint', 'slot']].drop_duplicates('mint', keep='first')
    T.to_parquet(tf)
    log(f'decoding slot 0-1 trades from {len(todo)} relay files ({len(T)} target launches)')
    with Pool(4, initializer=eb_init, initargs=(tf,)) as pool:
        for r in pool.imap_unordered(eb_work, todo):
            log(f'  eb {r}')


# ---- research/rugmodel/wf_f1.py (walk-forward F1 seed 1 scores) -------------------------------------------------------
def ensure_scores(D: pd.DataFrame, fp: list, last: str) -> None:
    import lightgbm as lgb
    os.makedirs(f'{CACHE}/scores', exist_ok=True)
    fs = fp + FAST
    dup = D.mint.duplicated(keep='first').to_numpy(); recre = (D.mint.duplicated(keep=False).to_numpy() & ~dup)
    L = D[~dup].reset_index(drop=True); recre = recre[~dup]
    L = L.assign(y=L.ret.clip(-1, 1))
    ok = (~L.gap.fillna(False).to_numpy(bool)) & ~recre & L.ret.notna().to_numpy()
    L = L[ok].reset_index(drop=True)
    days = sorted(L.day.unique())
    for d in [x for x in days if FIRST_OOS <= x <= last]:
        out = f'{CACHE}/scores/F1_s{SEED}_{d}.parquet'
        if os.path.exists(out):
            continue
        prev = days[days.index(d) - 1]
        tr = L[L.day < prev]; cu = L[L.day == prev]; te = L[L.day == d]
        m = lgb.train({**F1_PARAMS, 'seed': SEED}, lgb.Dataset(tr[fs], tr.y), num_boost_round=300)
        pc = m.predict(cu[fs]); cut = float(np.quantile(pc, 0.98)); cut99 = float(np.quantile(pc, 0.99))
        pd.DataFrame({'mint': te.mint.values, 'day': d, 's': m.predict(te[fs]), 'cut': cut, 'cut99': cut99}).to_parquet(out + '.tmp')
        os.replace(out + '.tmp', out)
        log(f'walk-forward F1 seed {SEED} {d}: train {len(tr)} rows (..{tr.day.max()}), cut {cut:.5f}')


# ---- research/rugmodel/build_rm.py (seed 1, same code) ----------------------------------------------------------------
def build_rm(L: pd.DataFrame, last: str):
    """L: launches from FIRST_RM (all rows, table order) with k_nm / k_sy. Returns (C candidates, F inputs, WI wallets)."""
    L = L.copy()
    L['order'] = np.arange(len(L))
    L = L[~L.mint.duplicated(keep='first')].reset_index(drop=True)
    n = len(L)
    ts = L.ts.to_numpy(np.int64); order = L.order.to_numpy(); secs = L.secs.fillna(0).to_numpy(float)
    ret = L.ret.to_numpy(float); gap = L.gap.fillna(False).to_numpy(bool)
    okres = ~gap & ~np.isnan(ret)
    vis = np.where(okres, ts + 2 + secs, np.inf)
    isrug = okres & (ret < -0.4)
    istp = okres & (L.why.to_numpy(object) == 'take profit')
    r1 = np.clip(np.nan_to_num(ret), -1, 1)
    dev = np.round(L.dev_sol.fillna(0).to_numpy(float), 3)
    srt = np.lexsort((order, ts)); rank = np.empty(n, np.int64); rank[srt] = np.arange(n)

    C = []
    for f in sorted(glob.glob(f'{CACHE}/scores/F1_s{SEED}_*.parquet')):
        if f[-18:-8] > last:
            continue
        d = pd.read_parquet(f); d['seed'] = SEED
        d['q90'] = d.s.quantile(0.90); C.append(d)
    C = pd.concat(C).drop_duplicates(['seed', 'mint'], keep='last')
    C['cand'] = C.s >= C.q90; C['pick'] = C.s >= C.cut
    C = C[C.cand | C.pick].reset_index(drop=True)
    log(f'candidate rows {len(C)}; days {C.day.min()}..{C.day.max()} ({C.day.nunique()})')
    idx_of = pd.Series(np.arange(n), index=L.mint)
    cidx = np.unique(idx_of.reindex(C.mint.unique()).dropna().astype(int).to_numpy())

    files = [f for f in sorted(glob.glob(f'{CACHE}/eb/*.parquet')) if os.path.basename(f)[:10] <= day_add(last, 1)]
    E = pd.concat([pd.read_parquet(f, columns=['mint', 'rel', 'sig', 'ei', 'is_buy', 'sol', 'user']) for f in files
                   if os.path.getsize(f) > 0], ignore_index=True)
    E = E.drop_duplicates(['sig', 'mint', 'user', 'sol', 'is_buy'])
    E = E[(E.is_buy == 1) & (E.rel <= 1)]
    E['li'] = idx_of.reindex(E.mint).to_numpy()
    E = E[E.li.notna()]; E['li'] = E.li.astype(np.int64)
    cr = L.creator.fillna('').to_numpy(object)
    E = E[E.user.to_numpy(object) != cr[E.li.to_numpy()]]
    B = E.groupby(['li', 'user']).sol.sum().reset_index()
    log(f'early buyer pairs {len(B)} on {B.li.nunique()} launches')

    def split_by(keys, vals):
        b = np.flatnonzero(keys[1:] != keys[:-1]) + 1
        return keys[np.r_[0, b]], np.split(vals, b)
    B = B.sort_values('li')
    buyers = [()] * n
    ks, vs = split_by(B.li.to_numpy(), B.user.to_numpy(object))
    for k, v in zip(ks, vs): buyers[k] = tuple(v)
    nb = np.array([len(b) for b in buyers])
    P = pd.concat([B[['li', 'user']], pd.DataFrame({'li': np.arange(n), 'user': cr})[cr != '']], ignore_index=True)
    P['rk'] = rank[P.li.to_numpy()]
    P = P.sort_values(['user', 'rk'])
    ks, vs = split_by(P.user.to_numpy(object), P.li.to_numpy())
    WI = dict(zip(ks, vs))

    def groups(key):
        k = L[key].to_numpy(object); G = {}
        s = pd.Series(np.arange(n)).groupby(k)
        for kk, ix in s.groups.items():
            if kk == '': continue
            ix = np.asarray(ix); G[kk] = ix[np.argsort(rank[ix])]
        return G, k
    GN, KN = groups('k_nm'); GS, KS = groups('k_sy')

    feat = {}
    def put(name, i, v):
        if name not in feat: feat[name] = np.full(len(cidx), np.nan)
        feat[name][i] = v

    for ci, i in enumerate(cidx):
        ti = ts[i]; td = ti + 1; ri = rank[i]
        for p, G, K in (('nm', GN, KN), ('sy', GS, KS)):
            g = G.get(K[i])
            if g is None:
                prev = np.empty(0, np.int64)
            else:
                prev = g[rank[g] < ri]; prev = prev[ts[prev] >= ti - 21600]
            pt = ts[prev]
            for w in (1, 5, 10, 30, 60):
                put(f'{p}_c{w}', ci, (pt >= ti - w * 60).sum())
            put(f'{p}_first_age', ci, (ti - pt.min()) / 60 if len(pt) else np.nan)
            for w in ((30, 60) if p == 'nm' else (30,)):
                j = prev[pt >= ti - w * 60]; v = j[vis[j] < td]
                put(f'{p}_v{w}', ci, len(v)); put(f'{p}_vrug{w}', ci, isrug[v].sum()); put(f'{p}_vtp{w}', ci, istp[v].sum())
                put(f'{p}_vrugsh{w}', ci, isrug[v].mean() if len(v) else np.nan)
                put(f'{p}_vret{w}', ci, r1[v].mean() if len(v) else np.nan)
            if p == 'nm':
                j = prev[pt >= ti - 3600]; v = j[vis[j] < td]
                if len(v):
                    vo = v[np.argsort(rank[v])]
                    first_up = r1[vo[0]] > 0.2
                    put('nm_bait', ci, float(first_up and isrug[v].any()))
                    tp_t = ts[v][istp[v]]; rg_t = ts[v][isrug[v]]
                    put('nm_bait2', ci, float(len(tp_t) > 0 and len(rg_t) > 0 and tp_t.min() < rg_t.min()))
                    lastj = v[np.argmax(vis[v])]
                    put('nm_last_ret', ci, r1[lastj]); put('nm_last_rug', ci, float(isrug[lastj]))
                    put('nm_since_vis_rug', ci, (td - vis[v][isrug[v]].max()) / 60 if isrug[v].any() else np.nan)
                else:
                    put('nm_bait', ci, 0.0); put('nm_bait2', ci, 0.0)
                put('dev_same_nm60', ci, ((dev[j] == dev[i]) & (dev[i] > 0)).sum() if len(j) else 0)
                Bi = set(buyers[i]); Wi = Bi | ({cr[i]} if cr[i] else set())
                for w in (30, 60):
                    jj = prev[pt >= ti - w * 60]
                    U = set()
                    for j2 in jj:
                        U.update(buyers[j2])
                        if cr[j2]: U.add(cr[j2])
                    put(f'fw_nm{w}', ci, len(Wi & U))
                    if w == 60:
                        put('fw_nm_sh60', ci, len(Bi & U) / len(Bi) if Bi else np.nan)
                        put('fw_cr_in_nm60', ci, float(cr[i] in U) if cr[i] else np.nan)
        Wl = list(set(buyers[i]) | ({cr[i]} if cr[i] else set()))
        put('fw_n', ci, len(Wl)); put('eb_n', ci, nb[i])
        lists, act, fresh, new, wv, wr = [], [], 0, 0, 0, 0
        for u in Wl:
            a = WI.get(u)
            if a is None: continue
            rk = rank[a]
            hi = np.searchsorted(rk, ri, 'left'); seg = a[:hi]
            if hi == 0: new += 1
            seg = seg[ts[seg] >= ti - 3600]
            lists.append(seg); act.append(len(seg))
            v = seg[vis[seg] < td]; wv += len(v); wr += isrug[v].sum()
            if len(seg) == 0: fresh += 1
        put('fw_idle_n', ci, fresh); put('fw_idle_sh', ci, fresh / len(Wl) if Wl else np.nan)
        put('fw_new_n', ci, new); put('fw_new_sh', ci, new / len(Wl) if Wl else np.nan)
        put('fw_act_med', ci, np.median(act) if act else np.nan); put('fw_act_max', ci, max(act) if act else np.nan)
        put('fw_w_vis60', ci, wv); put('fw_w_rug60', ci, wr); put('fw_w_rugsh60', ci, wr / wv if wv else np.nan)
        if lists and sum(len(x) for x in lists):
            allj = np.concatenate(lists); uj, cnt = np.unique(allj, return_counts=True)
            put('fw_any_max', ci, cnt.max()); put('fw_any_maxsh', ci, cnt.max() / len(Wl))
            for k in (2, 3):
                put(f'fw_any_n{k}', ci, (cnt >= k).sum())
            o = uj[cnt >= 2]; v = o[vis[o] < td]
            put('fw_ov_vis', ci, len(v)); put('fw_ov_rug', ci, isrug[v].sum())
            put('fw_ov_rugsh', ci, isrug[v].mean() if len(v) else np.nan); put('fw_ov_ret', ci, r1[v].mean() if len(v) else np.nan)
            o3 = uj[cnt >= 3]; v3 = o3[vis[o3] < td]
            put('fw_ov3_rug', ci, isrug[v3].sum()); put('fw_ov3_vis', ci, len(v3))
        else:
            for c in ('fw_any_max', 'fw_any_maxsh', 'fw_any_n2', 'fw_any_n3', 'fw_ov_vis', 'fw_ov_rug', 'fw_ov3_rug', 'fw_ov3_vis'):
                put(c, ci, 0.0)

    F = pd.DataFrame(feat); F.insert(0, 'mint', L.mint.to_numpy()[cidx])
    o = srt; dv = dev[o]; tt = ts[o]
    cnt = np.zeros(n)
    for val, g in pd.Series(np.arange(n)).groupby(dv):
        if val <= 0: continue
        g = np.asarray(g); t = tt[g]
        cnt[o[g]] = np.arange(len(g)) - np.searchsorted(t, t - 600, 'left')
    F['dev_same_any10'] = cnt[cidx]
    F['rug'] = isrug[cidx].astype(int); F['okres'] = okres[cidx]
    # every wallet seen as a slot 0-1 buyer / creator, with its first launch's ts ('new wallet' for aiden-live)
    first_ts = pd.Series(ts[P.li.to_numpy()], index=P.user.to_numpy(object)).groupby(level=0).min()
    log(f'rug-model inputs for {len(F)} candidate launches; {len(WI)} wallets')
    return C, F, first_ts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--last')
    ap.add_argument('--out')
    ap.add_argument('--install', action='store_true', help='write into models-live/ (aiden-live hot-reloads rug.json)')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--no-wait', action='store_true', help="don't wait for aiden-f1's model of LAST")
    ap.add_argument('--wait-hours', type=float, default=5.0)
    ap.add_argument('--seen-until', type=int, help='rug_seen.bin: wallets of launches with ts < this (default: end of LAST)')
    ap.add_argument('--feats-out', help='also write every candidate row (inputs, s, cut, p) here (parity checks)')
    a = ap.parse_args()
    import lightgbm as lgb
    t0 = time.time()
    now = dt.datetime.now(dt.timezone.utc)
    if a.last is None and (now.hour == 23 or (now.hour == 0 and now.minute < 40)):
        wake = (now + dt.timedelta(hours=2)).replace(hour=0, minute=45, second=0, microsecond=0)
        log(f'waiting until {wake.isoformat()} (pump-feed day not complete yet)')
        time.sleep(max(0, (wake - now).total_seconds()))
        now = dt.datetime.now(dt.timezone.utc)
    last = a.last or (now.date() - dt.timedelta(days=1)).isoformat()
    out = a.out or (f'{ROOT}/models-live' if a.install else None)
    if out is None:
        raise SystemExit('--out DIR or --install')
    os.makedirs(out, exist_ok=True)
    try:
        cur = json.load(open(f'{out}/rug.json'))
    except Exception:
        cur = {}
    if not a.force and cur.get('model_day') == last:
        log(f'{out} already holds the rug model of {last}: nothing to do')
        return 0
    if not a.no_wait:
        t1 = time.time()
        while True:
            try:
                md = json.load(open(f'{ROOT}/models-live/f1.json')).get('model_day')
            except Exception:
                md = None
            if md == last and os.path.exists(f'{PL}/launches/{last}.parquet'):
                break
            if time.time() - t1 > a.wait_hours * 3600:
                raise SystemExit(f'no F1 model of {last} within {a.wait_hours} h: no rug model (aiden-live keeps the old one)')
            time.sleep(30)
    files = sorted(f for f in glob.glob(f'{PL}/launches/*.parquet') if f1_daily.FIRST_DAY <= os.path.basename(f)[:10] <= last)
    fp = json.load(open(f'{ROOT}/models/meta.json'))['models']['fp']['features']
    assert len(fp) == 81
    base = ['mint', 'ts', 'slot', 'name', 'symbol', 'creator', 'dev_sol', 'ret', 'secs', 'why', 'gap', 'day']
    cols = base + [c for c in fp if c not in base]
    D = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    assert D.day.max() == last, D.day.max()
    D['k_nm'] = D.name.map(f1_daily.fold); D['k_sy'] = D.symbol.map(f1_daily.fold)
    log(f'LAST {last}: {len(D)} launch rows; fast inputs')
    D = pd.concat([D, f1_daily.fast_inputs(D)], axis=1)
    ensure_scores(D, fp, last)
    ensure_eb(last, D)
    L = D[D.day >= FIRST_RM].reset_index(drop=True)
    C, F, first_ts = build_rm(L, last)
    # train.py: candidates of seed 1 with inputs, fp / fast of the first copy of each mint
    X = D[~D.mint.duplicated(keep='first')][['mint'] + fp + FAST]
    R = F.merge(X, on='mint', how='left', validate='1:1')
    T = C.merge(R, on='mint', how='left', validate='m:1')
    T['margin'] = T.s - T.cut
    fs = fp + FAST + ['s', 'margin'] + BUR + WAL
    assert len(fs) == 158
    tr = T[(T.day <= last) & T.cand & T.okres]
    log(f'training rows {len(tr)} ({tr.day.min()}..{tr.day.max()}), rug share {tr.rug.mean():.4f}')
    m = lgb.train({**PARAMS, 'seed': SEED}, lgb.Dataset(tr[fs], tr['rug']), num_boost_round=ROUNDS)
    assert m.feature_name() == fs
    if a.feats_out:
        T['p'] = m.predict(T[fs])
        T.to_parquet(a.feats_out + '.tmp'); os.replace(a.feats_out + '.tmp', a.feats_out)
    # the 'new wallet' history
    seen_until = a.seen_until or day_ts(day_add(last, 1))
    w = first_ts[first_ts < seen_until].index.to_numpy(object)
    h = np.unique(np.array([int.from_bytes(b58dec(x)[:8], 'little') for x in w], dtype=np.uint64))
    h.astype('<u8').tofile(f'{out}/rug_seen.bin.tmp')
    seen_sha = sha256(f'{out}/rug_seen.bin.tmp')
    m.save_model(f'{out}/rug.txt.tmp')
    sha = sha256(f'{out}/rug.txt.tmp')
    meta = dict(model='rug', variant='full', file='rug.txt', sha256=sha, features=fs, n_features=len(fs), threshold=THRESHOLD,
                model_day=last, trading_day=day_add(last, 1), train_days=[str(tr.day.min()), str(tr.day.max())],
                train_rows=int(len(tr)), rug_share=float(tr.rug.mean()), seen_file='rug_seen.bin', seen_sha256=seen_sha,
                seen_until=int(seen_until), seen_wallets=int(len(h)), params={**PARAMS, 'seed': SEED, 'num_boost_round': ROUNDS},
                research='research/rugmodel build_rm.py + train.py (full, seed 1); learner/rug_daily.py',
                exported_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'))
    os.replace(f'{out}/rug_seen.bin.tmp', f'{out}/rug_seen.bin')
    os.replace(f'{out}/rug.txt.tmp', f'{out}/rug.txt')
    with open(f'{out}/rug.json.tmp', 'w') as f:
        json.dump(meta, f, indent=1)
    os.replace(f'{out}/rug.json.tmp', f'{out}/rug.json')
    log(f'wrote {out}/rug.txt + rug.json + rug_seen.bin ({len(h)} wallets < {seen_until}) model_day {last} in {time.time() - t0:.0f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
