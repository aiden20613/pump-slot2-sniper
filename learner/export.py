"""Daily export for aiden-paper: the three LightGBM models, their buy cutoffs, and the warm state.

    python learner/export.py [--last YYYY-MM-DD] [--out DIR] [--seed N]

LAST (default: the newest complete facts day, i.e. the newest day whose next day also has a facts file).
  * Features and history exactly as the research (scratch/fwd_dataset.py = clf_baseline.py after the leak fix,
    scratch/fwd_template.py = clf_template.py), over skadoosh facts days 2026-10-09 .. LAST.
  * Shape + repeat-wallet features exactly as scratch/clf_shape.py.
  * 'base' (27 features), 'template' (base + 9) and 'shape' (template + 13) LightGBM regressions on clip(ret, -1, 1),
    trained on days < LAST, scored on day LAST; cutoff = 98th percentile of that day's scores (out of sample for the
    bot's day LAST+1), cutoff_q99 = the 99th.
  * Writes DIR/base.txt, DIR/template.txt, DIR/shape.txt, DIR/state.bin (warm state as of the end of day LAST; the
    shape windows are an extension after the original 'END!' trailer, which older bots ignore), then DIR/meta.json
    last (the bot hot-reloads models when meta.json changes).
Read-only on skadoosh; meant to run under pm2 cron (single thread, niced)."""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import glob
import json
import os
import struct
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, '/root/skadoosh-pump')
from skadoosh.backtest import net_return  # noqa: E402

FD = '/root/skadoosh-pump/data/facts'
FIRST_DAY = '2026-10-09'
REVEAL = 150
LCOLS = ['mint', 'ts', 'creator', 'name', 'symbol', 'full_tx', 'cu_price', 'tip_lamports', 'alt', 's_trades', 's_rsr_sol',
         'dev_sol', 's_buy_sol', 's_sell_sol', 'creator_sell_sol', 'creator_first_sell_slot', 'gap',
         'e2_vsr', 'e2_vtr', 'e2_fee', 'e2_tp30_sl20_2m_vsr', 'e2_tp30_sl20_2m_vtr', 'e2_tp30_sl20_2m_fee',
         'e2_tp30_sl20_2m_why']
HIST = ['cr_prev', 'cr_prev_ret', 'cr_gap_min', 'nm_prev', 'nm_prev_ret', 'w_known', 'w_mean', 'w_max', 'w_min', 'w_pos',
        'w_hist_n']
FEATS = ['hour', 'full_tx', 'cu_price', 'tip_lamports', 'alt', 's_trades', 's_rsr_sol', 'dev_sol', 's_buy_sol',
         's_sell_sol', 'creator_sold_by_s1', 'n_buyers01', 'n_buyers0', 'max_buy', 'name_len', 'sym_upper'] + HIST
TPL = ['tpl_n_1h', 'tpl_n_6h', 'tpl_ret_6h', 'tpl_crash_6h', 'tpl_sold_6h', 'tpl_ret_1h', 'name_others_1h',
       'name_ret_6h', 'name_n_6h']
SHP = ['shp_n_1h', 'shp_n_6h', 'shp_ret_6h', 'shp_crash_6h', 'shp_ret_1h', 'csh_n_1h', 'csh_ret_6h', 'csh_crash_6h',
       'rw_max_1h', 'rw_max_6h', 'rw_n3_1h', 'rw_ret_6h', 'rw_crash_6h']
PARAMS = dict(objective='regression', learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=1)
ROUNDS = 300
QUANTILE = 0.98


def log(msg: str) -> None:
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    print(f'[{time.strftime("%H:%M:%S")}] {msg} [peak RSS {peak:.2f} GB]', flush=True)


def facts_days() -> list[str]:
    return sorted(os.path.basename(p)[9:19] for p in glob.glob(f'{FD}/launches-*.parquet'))


def newest_complete(days: list[str]) -> str:
    s = set(days)
    ok = [d for d in days if (dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat() in s]
    return ok[-1]


# ---------------------------------------------------------------- base features + history (fwd_dataset.py)
def base_dataset(days: list[str]):
    L = pd.concat([pd.read_parquet(f'{FD}/launches-{d}.parquet', columns=LCOLS) for d in days], ignore_index=True)
    L = L.drop_duplicates('mint').sort_values('ts').reset_index(drop=True)
    L['ret'] = net_return(L, 2, 'tp30_sl20_2m', 0.1, 0.0003, 0.0003)
    L['day'] = pd.to_datetime(L.ts, unit='s').dt.strftime('%Y-%m-%d')
    B = pd.concat([pd.read_parquet(f'{FD}/buys-{d}.parquet', columns=['mint', 'user', 'first_slot', 'buy_sol'])
                   for d in days], ignore_index=True)
    B = B[B.first_slot <= 1]
    log(f'launches {len(L)} early-buy rows {len(B)} days {len(days)}')
    g = B.groupby('mint')
    L['n_buyers01'] = L.mint.map(g.user.nunique()).fillna(0)
    L['n_buyers0'] = L.mint.map(B[B.first_slot == 0].groupby('mint').user.nunique()).fillna(0)
    L['max_buy'] = L.mint.map(g.buy_sol.max()).fillna(0)
    L['creator_sold_by_s1'] = (L.creator_first_sell_slot <= 1).astype(int)
    L['hour'] = pd.to_datetime(L.ts, unit='s').dt.hour
    for c in ('full_tx', 'alt'):
        L[c] = L[c].astype(float)
    L['name_len'] = L.name.fillna('').str.len()
    L['sym_upper'] = L.symbol.fillna('').map(lambda s: float(s.isupper()))

    buyers_of = B.groupby('mint').user.apply(list).to_dict()
    cr_n, cr_sum, cr_cnt = collections.Counter(), collections.Counter(), collections.Counter()
    nm_n, nm_sum, nm_cnt = collections.Counter(), collections.Counter(), collections.Counter()
    w_sum, w_cnt = collections.defaultdict(float), collections.Counter()
    cr_last = {}
    pending = collections.deque()
    feat = np.full((len(L), 11), np.nan)
    ts_a, cr_a, nm_a, ret_a, mint_a, gap_a = L.ts.to_numpy(), L.creator.to_numpy(), \
        L.name.fillna('').str.lower().to_numpy(), L.ret.to_numpy(), L.mint.to_numpy(), L.gap.to_numpy()
    for i in range(len(L)):
        t = ts_a[i]
        while pending and pending[0][0] <= t:
            _, c, n, r, ws = pending.popleft()
            cr_sum[c] += r; cr_cnt[c] += 1; nm_sum[n] += r; nm_cnt[n] += 1
            for w in ws:
                w_sum[w] += r; w_cnt[w] += 1
        c, n = cr_a[i], nm_a[i]
        ws = buyers_of.get(mint_a[i], [])
        known = [(w_sum[w] / w_cnt[w], w_cnt[w]) for w in ws if w_cnt[w] >= 3]
        feat[i] = [cr_n[c], cr_sum[c] / cr_cnt[c] if cr_cnt[c] else np.nan,
                   (t - cr_last[c]) / 60 if c in cr_last else np.nan,
                   nm_n[n], nm_sum[n] / nm_cnt[n] if nm_cnt[n] else np.nan,
                   len(known), np.mean([k[0] for k in known]) if known else np.nan,
                   max([k[0] for k in known]) if known else np.nan,
                   min([k[0] for k in known]) if known else np.nan,
                   np.mean([k[0] > 0 for k in known]) if known else np.nan,
                   sum(k[1] for k in known)]
        cr_n[c] += 1; nm_n[n] += 1; cr_last[c] = t
        if not gap_a[i] and ret_a[i] == ret_a[i]:
            pending.append((t + REVEAL, c, n, float(np.clip(ret_a[i], -1, 2)), ws))
    for k, c in enumerate(HIST):
        L[c] = feat[:, k]
    state = dict(cr_n=cr_n, cr_sum=cr_sum, cr_cnt=cr_cnt, cr_last=cr_last, nm_n=nm_n, nm_sum=nm_sum, nm_cnt=nm_cnt,
                 w_sum=w_sum, w_cnt=w_cnt, pending=pending)
    D = L[~L.gap & L.ret.notna()].reset_index(drop=True)
    state['buyers_of'] = buyers_of
    return L, D, state


# ---------------------------------------------------------------- template features (fwd_template.py)
def template_features(D0: pd.DataFrame, L: pd.DataFrame):
    F = L[['mint', 'name', 'creator', 'creator_sell_sol']]
    D = D0[['mint', 'ts', 'day', 'ret', 'dev_sol', 's_buy_sol']].merge(F, on='mint', how='left') \
        .sort_values('ts').reset_index(drop=True)
    ts = D.ts.to_numpy().astype(np.int64)
    ret = D.ret.clip(-1, 1).to_numpy()
    key = list(zip(np.round(D.dev_sol.fillna(0) / 0.05).astype(int),
                   np.round(np.log(D.s_buy_sol.fillna(0) + 0.1) / 0.15).astype(int)))
    nm = D.name.fillna('').str.lower().str.strip().to_numpy()
    cr = D.creator.fillna('').to_numpy()
    csold = (D.creator_sell_sol.fillna(0) > 0).to_numpy()
    seen1, seen6 = collections.defaultdict(collections.deque), collections.defaultdict(collections.deque)
    res = collections.defaultdict(collections.deque)
    nseen = collections.defaultdict(collections.deque)
    nres = collections.defaultdict(collections.deque)
    pend = collections.deque()
    out = np.full((len(D), 9), np.nan)
    for i in range(len(D)):
        t = ts[i]
        while pend and pend[0][0] <= t:
            rt, k, n, r, c, s = pend.popleft()
            res[k].append((rt, r, c, s)); nres[n].append((rt, r))
        k, n = key[i], nm[i]
        q1, q6, qr = seen1[k], seen6[k], res[k]
        while q1 and q1[0] <= t - 3600: q1.popleft()
        while q6 and q6[0] <= t - 21600: q6.popleft()
        while qr and qr[0][0] <= t - 21600: qr.popleft()
        r6 = [x for x in qr]
        r1 = [x for x in qr if x[0] > t - 3600]
        qn, qnr = nseen[n], nres[n]
        while qn and qn[0][0] <= t - 3600: qn.popleft()
        while qnr and qnr[0][0] <= t - 21600: qnr.popleft()
        out[i] = [len(q1), len(q6),
                  np.mean([x[1] for x in r6]) if len(r6) >= 5 else np.nan,
                  np.mean([x[2] for x in r6]) if len(r6) >= 5 else np.nan,
                  np.mean([x[3] for x in r6]) if len(r6) >= 5 else np.nan,
                  np.mean([x[1] for x in r1]) if len(r1) >= 3 else np.nan,
                  sum(1 for x in qn if x[1] != cr[i]) if n else 0,
                  np.mean([x[1] for x in qnr]) if (n and len(qnr) >= 1) else np.nan,
                  len(qnr) if n else 0]
        q1.append(t); q6.append(t)
        if n:
            qn.append((t, cr[i]))
        if not np.isnan(ret[i]):
            pend.append((t + 150, k, n, ret[i], ret[i] < -0.4, csold[i]))
    T = pd.DataFrame(out, columns=TPL)
    T['mint'] = D.mint.to_numpy()
    return T, dict(seen6=seen6, res=res, nseen=nseen, nres=nres, pend=pend)


# ---------------------------------------------------------------- shape + repeat-wallet features (clf_shape.py)
class Win:
    def __init__(self):
        self.seen1 = collections.defaultdict(collections.deque); self.seen6 = collections.defaultdict(collections.deque)
        self.res = collections.defaultdict(collections.deque)

    def counts(self, k, t):
        q1, q6, qr = self.seen1[k], self.seen6[k], self.res[k]
        while q1 and q1[0] <= t - 3600: q1.popleft()
        while q6 and q6[0] <= t - 21600: q6.popleft()
        while qr and qr[0][0] <= t - 21600: qr.popleft()
        r6 = list(qr); r1 = [x for x in r6 if x[0] > t - 3600]
        return (len(q1), len(q6), np.mean([x[1] for x in r6]) if len(r6) >= 5 else np.nan,
                np.mean([x[2] for x in r6]) if len(r6) >= 5 else np.nan, np.mean([x[1] for x in r1]) if len(r1) >= 3 else np.nan)

    def add(self, k, t):
        self.seen1[k].append(t); self.seen6[k].append(t)


EMPTY = collections.deque()  # stays empty: lookups of unknown wallets


def shape_features(D0: pd.DataFrame, buyers: dict):
    """clf_shape.py's 13 inputs over the dataset rows (same order as template_features: sort by ts)."""
    D = D0[['mint', 'ts', 'ret', 's_buy_sol', 'n_buyers01']].sort_values('ts').reset_index(drop=True)
    ts = D.ts.to_numpy().astype(np.int64); ret = D.ret.clip(-1, 1).to_numpy()
    sb = D.s_buy_sol.fillna(0).to_numpy(); nb = D.n_buyers01.fillna(0).to_numpy().astype(int)
    k1 = list(zip(np.round(np.log(sb + 0.1) / 0.15).astype(int).tolist(), np.minimum(nb, 15).tolist()))
    k2 = list(zip(np.round(np.log(sb + 0.1) / 0.30).astype(int).tolist(), (np.minimum(nb, 15) // 3).tolist()))
    mints = D.mint.to_numpy()
    W1, W2 = Win(), Win()
    wseen = collections.defaultdict(collections.deque)          # wallet -> launch ts (6 h)
    wres = collections.defaultdict(collections.deque)           # wallet -> (reveal ts, ret, crash)
    pend = collections.deque()
    out = np.full((len(D), len(SHP)), np.nan)
    for i in range(len(D)):
        t = ts[i]
        while pend and pend[0][0] <= t:
            rt, a, b, ws, r = pend.popleft()
            c = r < -0.4
            W1.res[a].append((rt, r, c)); W2.res[b].append((rt, r, c))
            for w in ws:
                wres[w].append((rt, r, c))
        a = W1.counts(k1[i], t); b = W2.counts(k2[i], t)
        ws = buyers.get(mints[i], [])
        best_w, best6, best1, n3 = None, 0, 0, 0
        for w in ws:
            q = wseen.get(w, EMPTY)
            while q and q[0] <= t - 21600: q.popleft()
            c6 = len(q); c1 = sum(1 for x in q if x > t - 3600)
            if c6 > best6: best6, best_w = c6, w
            best1 = max(best1, c1); n3 += c1 >= 3
        rr = cr = np.nan
        if best_w is not None:
            qr = wres.get(best_w, EMPTY)
            while qr and qr[0][0] <= t - 21600: qr.popleft()
            if len(qr) >= 3:
                rr = np.mean([x[1] for x in qr]); cr = np.mean([x[2] for x in qr])
        if i % 20000 == 0:
            # memory: drop wallets whose every entry is out of the 6 h window (they would be emptied on their next
            # use anyway; same results as clf_shape.py, ~1 GB less than one deque per wallet ever seen)
            for d_, f_ in ((wseen, lambda q: q[-1]), (wres, lambda q: q[-1][0])):
                for w in [w for w, q in d_.items() if not q or f_(q) <= t - 21600]:
                    del d_[w]
        out[i] = [a[0], a[1], a[2], a[3], a[4], b[0], b[2], b[3], best1, best6, n3, rr, cr]
        W1.add(k1[i], t); W2.add(k2[i], t)
        for w in ws:
            wseen[w].append(t)
        if not np.isnan(ret[i]):
            pend.append((t + 150, k1[i], k2[i], ws, ret[i]))
    T = pd.DataFrame(out, columns=SHP)
    T['mint'] = mints
    return T, dict(W1=W1, W2=W2, wseen=wseen, wres=wres, pend=pend)


# ---------------------------------------------------------------- warm state file
class W:
    def __init__(self):
        self.b = bytearray()

    def i64(self, v): self.b += struct.pack('<q', int(v))
    def u64(self, v): self.b += struct.pack('<Q', int(v))
    def u32(self, v): self.b += struct.pack('<I', int(v))
    def i32(self, v): self.b += struct.pack('<i', int(v))
    def f64(self, v): self.b += struct.pack('<d', float(v))
    def u8(self, v): self.b += struct.pack('<B', int(v))

    def s(self, v: str):
        e = v.encode('utf-8', errors='surrogatepass')
        self.u32(len(e)); self.b += e

    def key(self, v: str):  # a base58 public key, as text (the bot decodes it)
        self.s(v or '')


def write_state(path: str, end_ts: int, bs: dict, ts_: dict, ss: dict) -> dict:
    w = W()
    w.b += b'AIDST001'
    w.i64(end_ts)
    # creators: every creator ever seen
    cr_n, cr_sum, cr_cnt, cr_last = bs['cr_n'], bs['cr_sum'], bs['cr_cnt'], bs['cr_last']
    w.u64(len(cr_n))
    for c, n in cr_n.items():
        w.key(c); w.u32(n); w.f64(cr_sum.get(c, 0.0)); w.u32(cr_cnt.get(c, 0)); w.i64(cr_last.get(c, -(2 ** 62)))
    nm_n, nm_sum, nm_cnt = bs['nm_n'], bs['nm_sum'], bs['nm_cnt']
    w.u64(len(nm_n))
    for n, k in nm_n.items():
        w.s(n); w.u32(k); w.f64(nm_sum.get(n, 0.0)); w.u32(nm_cnt.get(n, 0))
    w_sum, w_cnt = bs['w_sum'], bs['w_cnt']
    w.u64(len(w_cnt))
    for u, k in w_cnt.items():
        w.key(u); w.f64(w_sum[u]); w.u32(k)
    w.u64(len(bs['pending']))
    for rt, c, n, r, ws in bs['pending']:
        w.i64(rt); w.key(c); w.s(n); w.f64(r); w.u32(len(ws))
        for u in ws:
            w.key(u)
    # template windows: only what can still count after end_ts
    lo6, lo1 = end_ts - 21600, end_ts - 3600
    seen = [(k, t) for k, q in ts_['seen6'].items() for t in q if t > lo6]
    w.u64(len(seen))
    for (a, b), t in seen:
        w.i32(a); w.i32(b); w.i64(t)
    res = [(k, x) for k, q in ts_['res'].items() for x in q if x[0] > lo6]
    w.u64(len(res))
    for (a, b), (rt, r, c, s) in res:
        w.i32(a); w.i32(b); w.i64(rt); w.f64(r); w.u8(bool(c)); w.u8(bool(s))
    ns = [(n, x) for n, q in ts_['nseen'].items() for x in q if x[0] > lo1]
    w.u64(len(ns))
    for n, (t, c) in ns:
        w.s(n); w.i64(t); w.key(c)
    nr = [(n, x) for n, q in ts_['nres'].items() for x in q if x[0] > lo6]
    w.u64(len(nr))
    for n, (rt, r) in nr:
        w.s(n); w.i64(rt); w.f64(r)
    w.u64(len(ts_['pend']))
    for rt, (a, b), n, r, c, s in ts_['pend']:
        w.i64(rt); w.i32(a); w.i32(b); w.s(n); w.f64(r); w.u8(bool(c)); w.u8(bool(s))
    w.b += b'END!'
    # ---- extension (bots without the shape model stop reading at the 'END!' above)
    w.b += b'SHP00001'

    def keyed(win):  # (key, ts) presence and (key, reveal, ret, crash) results still inside 6 h
        seen = [(k, t) for k, q in win.seen6.items() for t in q if t > lo6]
        w.u64(len(seen))
        for (a, b), t in seen:
            w.i32(a); w.i32(b); w.i64(t)
        res = [(k, x) for k, q in win.res.items() for x in q if x[0] > lo6]
        w.u64(len(res))
        for (a, b), (rt, r, c) in res:
            w.i32(a); w.i32(b); w.i64(rt); w.f64(r); w.u8(bool(c))
        return len(seen), len(res)
    shp_n = keyed(ss['W1'])
    csh_n = keyed(ss['W2'])
    ws = [(u, t) for u, q in ss['wseen'].items() for t in q if t > lo6]
    w.u64(len(ws))
    for u, t in ws:
        w.key(u); w.i64(t)
    wr = [(u, x) for u, q in ss['wres'].items() for x in q if x[0] > lo6]
    w.u64(len(wr))
    for u, (rt, r, c) in wr:
        w.key(u); w.i64(rt); w.f64(r); w.u8(bool(c))
    w.u64(len(ss['pend']))
    for rt, (a1, b1), (a2, b2), us, r in ss['pend']:
        w.i64(rt); w.i32(a1); w.i32(b1); w.i32(a2); w.i32(b2); w.f64(r); w.u32(len(us))
        for u in us:
            w.key(u)
    w.b += b'END!'
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        f.write(w.b)
    os.replace(tmp, path)
    return dict(creators=len(cr_n), names=len(nm_n), wallets=len(w_cnt), pending=len(bs['pending']),
                tpl_seen=len(seen), tpl_res=len(res), name_seen=len(ns), name_res=len(nr), tpl_pend=len(ts_['pend']),
                shp_seen=shp_n[0], shp_res=shp_n[1], csh_seen=csh_n[0], csh_res=csh_n[1], wallet_seen=len(ws),
                wallet_res=len(wr), shp_pend=len(ss['pend']), bytes=len(w.b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--last', help='last facts day (default: newest complete)')
    ap.add_argument('--out', '--out-dir', dest='out',
                    default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models'),
                    help='output directory (default: models/, which the running bot hot-reloads)')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--dump-features', help='parquet path: also write every launch\'s features (checks)')
    a = ap.parse_args()
    import lightgbm as lgb
    t0 = time.time()
    all_days = facts_days()
    last = a.last or newest_complete(all_days)
    days = [d for d in all_days if FIRST_DAY <= d <= last]
    end_ts = int(pd.Timestamp(last, tz='UTC').timestamp()) + 86400
    log(f'LAST {last} ({len(days)} facts days {days[0]}..{days[-1]}), out {a.out}')
    L, D, bs = base_dataset(days)
    log(f'base features + history {time.time() - t0:.0f}s; dataset rows {len(D)}')
    T, ts_ = template_features(D, L)
    T = T.set_index('mint').reindex(D.mint)  # = a left merge on the (unique) mint, without copying D
    for c in TPL:
        D[c] = T[c].to_numpy()
    del T
    log(f'template features {time.time() - t0:.0f}s')
    S_, ss = shape_features(D, bs.pop('buyers_of'))
    del L
    S_ = S_.set_index('mint').reindex(D.mint)
    for c in SHP:
        D[c] = S_[c].to_numpy()
    del S_
    log(f'shape features {time.time() - t0:.0f}s')
    if a.dump_features:
        D[['mint', 'ts', 'day', 'ret'] + FEATS + TPL + SHP].to_parquet(a.dump_features)
    os.makedirs(a.out, exist_ok=True)
    st = write_state(os.path.join(a.out, 'state.bin'), end_ts, bs, ts_, ss)
    log(f'state written {st} ({time.time() - t0:.0f}s)')
    D['y'] = D.ret.clip(-1, 1)
    tr, te = D[D.day < last], D[D.day == last]
    meta = dict(last_day=last, state_end_ts=end_ts, train_days=[str(tr.day.min()), str(tr.day.max())],
                train_rows=int(len(tr)), cutoff_day=last, cutoff_rows=int(len(te)), quantile=QUANTILE,
                params={**PARAMS, 'seed': a.seed, 'num_boost_round': ROUNDS}, state='state.bin', state_stats=st,
                models={})
    for name, fs in (('base', FEATS), ('template', FEATS + TPL), ('shape', FEATS + TPL + SHP)):
        m = lgb.train({**PARAMS, 'seed': a.seed}, lgb.Dataset(tr[fs], tr.y), num_boost_round=ROUNDS)
        s = m.predict(te[fs])
        cut = float(np.quantile(s, QUANTILE))
        path = os.path.join(a.out, f'{name}.txt')
        m.save_model(path + '.tmp')
        os.replace(path + '.tmp', path)
        # cutoff_q99: the top-1% line, read only by aiden-viewer's "Top 1%" filter (the bot ignores it)
        meta['models'][name] = dict(file=f'{name}.txt', features=fs, cutoff=cut, score_mean=float(s.mean()),
                                    cutoff_q99=float(np.quantile(s, 0.99)))
        log(f'{name}: trained on {len(tr)} rows ({meta["train_days"][0]}..{meta["train_days"][1]}), '
            f'cutoff {cut:.6f} on {last} ({len(te)} launches) {time.time() - t0:.0f}s')
    meta['exported_at'] = dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
    tmp = os.path.join(a.out, 'meta.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, os.path.join(a.out, 'meta.json'))
    log(f'done {time.time() - t0:.0f}s')
    return 0


if __name__ == '__main__':
    sys.exit(main())
