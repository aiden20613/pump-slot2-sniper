"""2 Dec (no export yet): rug TYPE of every F1 pick the live bot wanted on 2 Dec 00:00 -> now (bought or vetoed), from pump-feed relay
frames (read-only), with the exact label rules: old factory (labels.py F1/F2/U types) and v2 (labels2.py solo fast dump).
ret = real live ret for bought coins, data/outcomes.jsonl ret for the others. -> day2_types.parquet, day2.txt"""
import sys, os, gzip, zlib, base64, struct, glob, json, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/learner/fac')
from rx import b58enc, RE_TE, RE_SLOT, RE_SIG, RE_RECV, u64
from xr import b58dec
R = '/root/aiden-bot/research/fastrug'
E1 = 1796169600
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if (d.get('at') or 0) >= E1 and d.get('want'): D[d['mint']] = d
TR = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= E1: TR[t['id']] = t
MINTS = sorted(set(D) | {t['mint'] for t in TR.values()})
INFO = {}
for m in MINTS:
    d = D.get(m, {}); INFO[m] = dict(ts=d.get('t0'), cslot=d.get('c_slot'))
for t in TR.values():
    INFO[t['mint']].update(ts=t['t0'], cslot=t['c_slot'], creator=t['creator'])
KEYS = {base64.b64encode(b58dec(m)[1:25]): m for m in MINTS}
def work(f):
    rows = []; err = ''; seen = set()
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'vdt/007m' not in line or b'logsNotification' not in line[:2000] or b'"err":null' not in line: continue
                tes = RE_TE.findall(line); hit = None
                for ei, p in enumerate(tes):
                    m = KEYS.get(p[12:44])
                    if m is None: continue
                    if hit is None:
                        ms = RE_SLOT.search(line); mg = RE_SIG.search(line)
                        if not ms or not mg: break
                        slot = int(ms.group(1)); sig = mg.group(1).decode(); mr = RE_RECV.search(line[:400]); hit = True
                    if (sig, ei) in seen: continue
                    try: d = base64.b64decode(p + b'=' * (-len(p) % 4))
                    except Exception: continue
                    if len(d) < 129: continue
                    seen.add((sig, ei))
                    rows.append((m, slot, sig, ei, d[56], u64(d, 40) / 1e9, b58enc(d[57:89]), struct.unpack_from('<q', d, 89)[0], u64(d, 97), u64(d, 105),
                                 int(mr.group(1)) if mr else -1))
    except (EOFError, zlib.error, OSError) as e:
        err = repr(e)[:80]
    return rows, f, err
if __name__ == '__main__':
    files = sorted(glob.glob('/root/pump-feed/data/frames/2026-12-02/relay-??.ndjson.gz')) + ['/root/pump-feed/data/frames/2026-12-01/relay-23.ndjson.gz']
    allr = []
    with Pool(4) as pool:
        for rows, f, err in pool.imap_unordered(work, files):
            allr += rows; print(f.split('/')[-1], len(rows), err, flush=True)
    T = pd.DataFrame(allr, columns=['mint', 'slot', 'sig', 'ei', 'is_buy', 'sol', 'user', 'ets', 'vsr', 'vtr', 'recv_us']).drop_duplicates(['sig', 'ei'])
    O = {}
    for l in open('/root/aiden-bot/data/outcomes.jsonl'):
        o = json.loads(l)
        if o['ts'] >= E1 - 300: O[o['mint']] = o
    res = []
    for m, g in T.groupby('mint'):
        inf = INFO[m]; ts = inf.get('ts'); cs = inf.get('cslot')
        if ts is None or cs is None: continue
        g = g[(g.ets - ts <= 150) & (g.slot >= cs)].sort_values(['slot', 'recv_us', 'ei'])
        cr = inf.get('creator')
        rel = (g.slot - cs).to_numpy(); u = g.user.to_numpy(object); ib = g.is_buy.to_numpy(); sl = g.slot.to_numpy(); sol = g.sol.to_numpy()
        t = (g.ets - ts).to_numpy(); px = (g.vsr / g.vtr).to_numpy()
        if cr is None and len(g): cr = None
        role = {}; role2 = {}
        for ui, b, r in zip(u, ib, rel):
            if ui in role: continue
            role[ui] = 'creator' if ui == cr else ('unbought' if not b else ('b01' if r <= 1 else ('b2' if r == 2 else 'late')))
            role2[ui] = 'dev' if ui == cr else ('unb' if not b else ('s01' if r <= 1 else 'late'))
        o = O.get(m, {}); ret = o.get('ret')
        dd = dict(mint=m, ret_paper=ret, n_tr=len(g))
        pre = rel <= 2
        if pre.any():
            pe = px[pre][-1]; post = (rel > 2) & (t <= 120); k = np.nonzero(post & (px <= 0.8 * pe))[0]
            dd['entry_mc'] = pe * 1e6
            if len(k):
                cs2 = sl[k[0]]; win = (ib == 0) & (sl >= cs2 - 3) & (sl <= cs2); trig = (ib == 0) & (sl == cs2); tot = sol[win].sum()
                rw = np.array([role[x] for x in u]); r2 = np.array([role2[x] for x in u])
                h = {ro: (sol[win & (rw == ro)].sum() / tot if tot > 0 else 0) for ro in ('creator', 'b01', 'unbought')}
                tsh = sol[trig].sum() / tot if tot else 0; crew = len(set(u[trig & np.isin(r2, ['dev', 's01', 'unb'])]))
                coord = crew >= 3 and tsh >= 0.6; cw = h['creator'] + h['b01'] + h['unbought']
                typ = 'F1' if coord and cw >= 0.7 and h['unbought'] >= 0.3 else 'F2' if coord and cw >= 0.7 else 'D' if h['creator'] >= 0.5 else 'S' if h['b01'] >= 0.5 else 'U' if h['unbought'] >= 0.5 else 'O'
                ss = pd.Series(sol[win]).groupby(u[win]).sum().sort_values(ascending=False) if tot > 0 else pd.Series(dtype=float)
                dm = ss.index[0] if len(ss) else None
                b = (ib == 1) & (u == dm); fr = int(rel[b].min()) if b.any() else -1
                own = float(sol[(ib == 1) & (u == dm) & (rel == 0)].sum())
                drole = 'creator' if dm == cr else ('unbought' if fr < 0 else f'b{min(fr, 3)}')
                dd.update(type=typ, d_t=float(t[k[0]]), d_top=float(ss.iloc[0] / tot) if len(ss) else np.nan, d_role=drole, d_own=own,
                          peak_mc=float(px[:k[0]].max() * 1e6), dumper=dm)
        res.append(dd)
    X = pd.DataFrame(res)
    bought = {}
    for t in TR.values(): bought.setdefault(t['mint'], []).append(t)
    X['bought_legs'] = X.mint.map(lambda m: len(bought.get(m, [])))
    X['net'] = X.mint.map(lambda m: sum((t.get('chain_net_sol') if t.get('chain_net_sol') is not None else t.get('net_sol') or 0) for t in bought.get(m, [])))
    X['live_ret'] = X.mint.map(lambda m: bought[m][0].get('ret') if m in bought else np.nan)
    X['vetoed'] = X.mint.map(lambda m: 'factory model' in str(D.get(m, {}).get('why')))
    X['fac_p'] = X.mint.map(lambda m: D.get(m, {}).get('fac_p'))
    X['name'] = X.mint.map(lambda m: D.get(m, {}).get('name') or next((t.get('name') for t in bought.get(m, [])), None))
    r = X.live_ret.fillna(X.ret_paper); X['rug'] = r < -0.4
    X['old_fac'] = X.rug & X.type.isin(['F1', 'F2', 'U'])
    X['v2'] = X.rug & ~X.old_fac & (X.d_top >= 0.8) & X.d_role.isin(['creator', 'b0']) & (X.d_own >= 3) & (X.d_t <= 10)
    X.to_parquet(f'{R}/day2_types.parquet')
    out = [time.strftime('2 Dec 00:00 -> %H:%M UTC', time.gmtime()), f'F1 picks wanted {len(D)}, bought coins {X.bought_legs.gt(0).sum()} ({X.bought_legs.sum()} legs), decoded {len(X)}']
    B = X[X.bought_legs > 0]
    out.append(f"bought coins: rugs {int(B.rug.sum())}, old factory {int(B.old_fac.sum())}, v2 {int(B.v2.sum())}, other rugs {int((B.rug & ~B.old_fac & ~B.v2).sum())}")
    out.append(f"  SOL: rugs {B[B.rug].net.sum():+.3f} (old factory {B[B.old_fac].net.sum():+.3f}, v2 {B[B.v2].net.sum():+.3f}), all {B.net.sum():+.3f}")
    out.append(f"  rugged buys entry mcap median {B[B.rug].entry_mc.median():.0f} SOL, peak median {B[B.rug].peak_mc.median():.0f}, dump after {B[B.rug].d_t.median():.0f} s")
    for g, nm in ((B[B.old_fac], 'old factory'), (B[B.v2], 'v2'), (B[B.rug & ~B.old_fac & ~B.v2], 'other rug')):
        if len(g): out.append(f"  {nm:12s} n {len(g):3d} entry mc {g.entry_mc.median():5.0f} peak {g.peak_mc.median():5.0f} dump {g.d_t.median():4.0f}s live fac_p median {g.fac_p.median():.2f}")
    txt = '\n'.join(out); print(txt); open(f'{R}/day2.txt', 'w').write(txt + '\n')
