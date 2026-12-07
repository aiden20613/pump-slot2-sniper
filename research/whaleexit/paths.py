"""Build per-buy price paths (0-600 s after create) for the whale-bot buy list and compute every exit variant's return.
Inputs: scratch/whaleexit/buys_all.json (whale-replay buy decisions 30 Nov - 7 Dec), ev/*.pkl (extract.py), data/outcomes.jsonl.
Output: scratch/whaleexit/res.parquet (one row per buy: day, t0, w_user, cluster, c2, outcome ret, path ret/hold per variant).
Live exit semantics: entry = price at end of slot <= trig_slot (slot 2); TP/SL checked per event; fill = price at the end of the
slot that triggered; time exit = last price at dt <= limit. run: img venv python paths.py"""
import json, glob, pickle, collections, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/whaleexit'
B = pd.DataFrame(json.load(open(f'{S}/buys_all.json')))
E = collections.defaultdict(dict)
for f in sorted(glob.glob(f'{S}/ev/*.pkl')):
    for e in pickle.load(open(f, 'rb')):
        E[e[0]].setdefault((e[8], e[9]), e)          # relay holds each tx twice: dedupe by (signature, event index)
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l); O[o['mint']] = o
# c2 flags: P2_final (30 Nov - 6 Dec) + unseen links replay (6 Dec 21h - 7 Dec ~10h)
C2 = {}
for f in sorted(glob.glob('/root/.hermes/cache/scratch/whalec2/rp_P2_final/*.jsonl')) + ['/root/.hermes/cache/scratch/whalec2/unseen/rp/links.jsonl']:
    for l in open(f):
        if '"c2"' not in l: continue
        d = json.loads(l)
        if d.get('type') == 'dec' and d.get('buy') and 'c2' in d: C2.setdefault(d['mint'], d['c2'])
# whale clusters: union-find over whale-whale edges
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for a, b, *_ in json.load(open('/root/aiden-bot/research/walletlink/whale_groups.json'))['ww']: par[find(a)] = find(b)

def variants():
    V = []
    for tl in (120, 180, 300):
        for tp in (0.3, 0.5, 0.75, 1.0, 1.5, None):
            V.append(dict(name=f"TP {'none' if tp is None else f'+{int(tp*100)}%'} / SL -20% / {tl}s", kind='fix', tp=tp, tl=tl))
    for x in (0.3, 0.75):
        for y in (0.10, 0.15, 0.25):
            V.append(dict(name=f"trail: after +{int(x*100)}% sell {int(y*100)}% off high / SL -20% / 300s", kind='trail', x=x, y=y, tl=300))
    for tl in (120, 300):
        for n in (0, 2, 5, 10):
            V.append(dict(name=f"sell {'on whale buy' if n == 0 else f'{n}s after whale buy'} / SL -20% / {tl}s", kind='whale', n=n, tl=tl))
    return V
V = variants()

def run(v, pr, dt, sl_end, wdt, wk):
    """pr = price/entry-1 per event, dt = secs after create per event, sl_end[k] = price at end of event k's slot.
    returns (ret, exit secs after create)"""
    tl = v['tl']; hi = 0.0; armed = False
    for k in range(len(pr)):
        if dt[k] > tl: break
        p = pr[k]
        if v['kind'] == 'whale' and wdt is not None:
            if v['n'] == 0 and k >= wk: return sl_end[k], dt[k]   # sell in the whale's slot (fill = end of that slot)
            if v['n'] > 0 and dt[k] >= wdt + v['n']: return p, dt[k]  # first trade at/after whale time + N s
        if p <= -0.2: return sl_end[k], dt[k]
        if v['kind'] == 'fix' and v['tp'] is not None and p >= v['tp']: return sl_end[k], dt[k]
        if v['kind'] == 'trail':
            hi = max(hi, p)
            if hi >= v['x']: armed = True
            if armed and (1 + p) <= (1 + hi) * (1 - v['y']): return sl_end[k], dt[k]
    m = dt <= tl
    return (pr[m][-1] if m.any() else 0.0), tl

rows = []
for r in B.itertuples():
    ev = sorted(E.get(r.mint, {}).values(), key=lambda e: (e[1], e[10], e[9]))
    if not ev: rows.append(dict(mint=r.mint, ok=False)); continue
    pre = [e for e in ev if e[1] <= r.trig_slot]; post = [e for e in ev if e[1] > r.trig_slot and e[2] - r.t0 <= 600]
    if not pre: rows.append(dict(mint=r.mint, ok=False)); continue
    p0 = pre[-1][6] / pre[-1][7]
    creator = next((e[5] for e in ev if e[1] == r.c_slot and e[3]), None)
    pr = np.array([e[6] / e[7] / p0 - 1 for e in post]); dt = np.array([e[2] - r.t0 for e in post], float)
    slots = [e[1] for e in post]; sl_end = pr.copy()
    for k in range(len(pr) - 2, -1, -1):
        if slots[k] == slots[k + 1]: sl_end[k] = sl_end[k + 1]
    wk = next((k for k, e in enumerate(post) if e[3] and e[4] >= 15 and e[5] != creator), None)
    wh = [post[wk]] if wk is not None else []
    wdt = (wh[0][2] - r.t0) if wh else None
    o = O.get(r.mint)
    d = dict(mint=r.mint, ok=True, day=r.day, t0=r.t0, w_user=r.w_user, cluster=find(r.w_user), c2=C2.get(r.mint),
             out_ret=o['ret'] if o else np.nan, out_why=o['why'] if o else None, out_secs=o['secs'] if o else np.nan,
             whale_dt=wdt, whale_sol=wh[0][4] if wh else np.nan, peak180=pr[dt <= 180].max() if (dt <= 180).any() else 0.0, n_ev=len(pr))
    for j, v in enumerate(V):
        ret, xt = run(v, pr, dt, sl_end, wdt, wk) if len(pr) else (0.0, v['tl'])
        d[f'r{j}'] = ret; d[f'h{j}'] = xt
    rows.append(d)
R = pd.DataFrame(rows)
R.to_parquet(f'{S}/res.parquet'); json.dump([v['name'] for v in V], open(f'{S}/variants.json', 'w'))
print(len(R), 'buys;', int(R.ok.sum()), 'with paths;', int(R.out_ret.notna().sum()), 'with engine outcome')
