"""[ext: same as pit_bt.py on ext/ data through 6 Dec ~22:37 UTC; outputs *_ext]
Point-in-time whale clusters + backtest of link variants of the whale rule (dev N1 M60, max 5 open, 0.03 SOL).
Whale: a wallet becomes known at its first whale buy (>= 15 SOL, non-creator, after slot 2, <= 180 s; launch_pit.parquet).
Cluster of a known whale at time t: the whale + every wallet with a STRONG edge (edges.py: cosign, paid_by, >= 0.05 SOL
transfer, close/rent, airdrop fee payer) in the whale's own history with tx time < t. Edge active from max(tx time, whale
known time). Hubs: program-owned accounts, fixed non-wallets, Jito tips. Groups: union-find over whales and the cluster
wallets that are launch participants (creator or slot 0-1 buyer of any table launch), so a shared bundle wallet joins 2
whales into one group from the moment both edges are active.
A launch is linked when its creator or a slot 0-1 buyer is an active cluster wallet before its create time.
P&L per buy = size*(ret+0.006) - 0.0006 (stored slot-2 ret under live exits, as keystop.py).
run: skadoosh python pit_bt.py   out: pit/bt_pit.csv, pit/bt_days.csv, pit/curves.json, pit/satoshi.csv, pit/linked_pit.parquet"""
import sys, json, zlib, sqlite3, collections, bisect, time
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/walletlink')
_a = sys.argv; sys.argv = sys.argv[:1]
import edges as E, rpc
sys.argv = _a
S = '/root/.hermes/cache/scratch/walletlink/pit'; OUT = '/root/aiden-bot/research/walletlink/pit'
STR = {'cosign', 'paid_by', 'sol_in', 'sol_out', 'close_in', 'rent_to', 'airdrop_fp'}
JITO = {'96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5', 'HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe', 'Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY',
        'ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49', 'DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh', 'ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt',
        'DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL', '3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT'}
OOS = '2026-12-05'
import os
LAG = int(os.environ.get('LAG', '0'))  # seconds: live index refresh delay (activation = max(tx time, whale known) + LAG)
SUF = os.environ.get('SUF', '_ext')
T = pd.read_parquet(f'{S}/ext/launch_pit.parquet').sort_values(['ts', 'slot'], kind='stable').reset_index(drop=True)
S0 = pd.read_parquet(f'{S}/ext/s0.parquet'); S0 = S0[S0.isb == 1]
row_of_mid = dict(zip(T.mid, T.index))
parts = collections.defaultdict(set)
for m, u in zip(S0.mid.values, S0.user.values): parts[row_of_mid[m]].add(u)
for i, c in enumerate(T.creator.values): parts[i].add(c)
participants = set().union(*parts.values())
# whale known times
WT = T[T.whale].sort_values('w_ets')
known = WT.groupby('w_user').w_ets.min().to_dict()
# whale histories -> strict strong edges
db = sqlite3.connect(f'{S}/hist_pit.sqlite')
H = collections.defaultdict(list); cover = {}
for k, m, blob in db.execute('select addr, meta, txs from h'):
    a = k.split('|')[0]
    if a not in known: continue
    txs = json.loads(zlib.decompress(blob)); mm = json.loads(m)
    H[a] += txs
    c = cover.setdefault(a, [9e18, 0, False]); c[0] = min(c[0], mm.get('first') or 9e18); c[1] = max(c[1], mm.get('last') or 0)
    c[2] = c[2] or (mm.get('busy') and k.endswith('|older'))
first_edge = {}  # (whale, X) -> (bt, kind, sig)
for w, txs in H.items():
    seen = set(); txs = [t for t in txs if t['sig'] not in seen and not seen.add(t['sig'])]
    for o, kind, sig, bt, sol in E.edges(w, txs):
        if kind not in STR or o == w or o in JITO or bt is None: continue
        k = (w, o)
        if k not in first_edge or bt < first_edge[k][0]: first_edge[k] = (bt, kind, sig)
print('whales known', len(known), 'with history', len(H), 'capped (20k) histories', sum(1 for c in cover.values() if c[2]), 'strong edges', len(first_edge))
# program-owned participants in any cluster -> hubs
cand = sorted({o for (w, o) in first_edge if o in participants and o not in known})
own = rpc.accounts(cand)
hub = {a for a, v in own.items() if v is not None and v[0] != '11111111111111111111111111111111'}
print('cluster wallets that are launch participants', len(cand), 'program-owned (dropped)', len(hub), 'rpc', rpc.STATS)
# activation events
ev = []
for (w, o), (bt, kind, sig) in first_edge.items():
    if o in hub: continue
    ev.append((max(bt, known[w]) + LAG, w, o, kind))
for w, t in known.items(): ev.append((t, w, w, 'self'))
ev.sort()
nwh = collections.Counter(o for _, w, o, k in ev if k != 'self')
# union-find
par = {}
def f(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
active = {}  # wallet -> (activation time, whale, kind)
ts = T.ts.values; n = len(T)
linked = np.zeros(n, bool); lk_via = [''] * n; lk_age = np.full(n, np.nan); groups = [frozenset()] * n; lk_whales = [frozenset()] * n
e = 0; wroot_at = {}  # for trigger whale group lookup at decision time
# recent whale events for variant d / trigger groups
wev = list(zip(WT.w_ets.values, WT.w_user.values, WT.mid.values))
whale_root_at = [None] * n  # root of the whale of launch i at its own create time not needed
dec_roots = {}  # i -> {whale: root} for whales relevant to i (trigger candidates)
recent = collections.deque(); wi = 0
d_hit = np.zeros(n, bool)
keys = T.dev4.values
# trigger candidates for rule a: whale launches j in same dev4 within 60 min with w_ets <= ts_i
trig = [None] * n
idx = collections.defaultdict(list)
for i in range(n):
    k = keys[i]
    if k != k or k == 0: continue
    prev = [j for j in idx[k] if ts[j] >= ts[i] - 3600]
    tw = [T.w_user.values[j] for j in prev if T.w_ets.values[j] == T.w_ets.values[j] and T.w_ets.values[j] <= ts[i]]
    if prev and tw: trig[i] = tw
    idx[k].append(i)
trig_groups = [None] * n
for i in range(n):
    t = ts[i]
    while e < len(ev) and ev[e][0] < t:
        at, w, o, kind = ev[e]; e += 1
        if o not in active: active[o] = (at, w, kind)
        if o == w or o in participants or o in known: par.setdefault(o, o); par.setdefault(w, w); par[f(o)] = f(w)
    while wi < len(wev) and wev[wi][0] <= t:
        recent.append(wev[wi]); wi += 1
    while recent and recent[0][0] < t - 3600: recent.popleft()
    g = set(); via = None; age = None; ws = set()
    for u in parts[i]:
        a = active.get(u)
        if a is not None:
            g.add(f(u)); ws.add(a[1])
            if age is None or t - a[0] > age: age = t - a[0]; via = f'{u[:8]}<{a[2]}>{a[1][:6]}'
    if g:
        linked[i] = True; groups[i] = frozenset(g); lk_via[i] = via; lk_age[i] = age; lk_whales[i] = frozenset(ws)
        if any(f(u) in g for _, u, _ in recent): d_hit[i] = True
    if trig[i]: trig_groups[i] = {f(w) for w in trig[i]}
T['linked'] = linked; T['lk_via'] = lk_via; T['lk_age_s'] = lk_age
T['n_groups'] = [len(x) for x in groups]
print('active cluster wallets at end', len(active), 'groups (roots over whales)', len({f(w) for w in known}))
# variant selections
base = [i for i in range(n) if trig[i]]
L = linked
same = lambda i: bool(groups[i] & trig_groups[i])
selA = base
selB = [i for i in base if L[i]]
selC = [i for i in base if not (L[i] and not same(i))]       # skip copies linked to a DIFFERENT cluster only
selC2 = [i for i in base if L[i] and same(i)]               # linked to the triggering whale's own cluster
selD = [i for i in range(n) if d_hit[i]]
retv = T.ret.values; hold = T.secs.fillna(120).values; day = T.day.values
def run(sel, size=0.03):
    open_ = []; out = []
    for i in sorted(set(sel)):
        if retv[i] != retv[i]: continue
        open_ = [x for x in open_ if x > ts[i]]
        if len(open_) >= 5: continue
        open_.append(ts[i] + hold[i]); out.append(i)
    out = np.array(out, int)
    return out, size * (retv[out] + 0.006) - 0.0006
def stats(out, p, mask, size=0.03):
    o = out[mask]; q = p[mask]
    if not len(q): return dict(buys=0, pnl=0.0, drop=0.0, ratio=None, per_buy_pct=None, win=None)
    c = np.cumsum(q); dd = float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c))
    return dict(buys=len(q), pnl=round(float(q.sum()), 3), drop=round(dd, 3), ratio=round(float(q.sum()) / dd, 2) if dd > 0 else None,
                per_buy_pct=round(100 * float(q.mean()) / size, 1), win=round(100 * float((retv[o] > 0).mean()), 1))
V = [('a live rule', selA, 0.03), ('b linked copies only', selB, 0.03), ('c skip copies linked to another cluster', selC, 0.03),
     ('c2 linked to the trigger whale cluster only', selC2, 0.03), ('d cluster trigger (no dev match)', selD, 0.03),
     ('e = b at 0.05 SOL', selB, 0.05), ('f = c2 at 0.06 SOL', selC2, 0.06)]
R = []; Dd = []; curves = {}
for lab, sel, size in V:
    out, p = run(sel, size)
    for per, mask in (('30 Nov-4 Dec', day[out] < OOS), ('5 Dec-now (unseen)', day[out] >= OOS), ('all days', np.ones(len(out), bool))):
        R.append(dict(variant=lab, period=per, **stats(out, p, mask, size)))
    for d in sorted(set(day)):
        m = day[out] == d; Dd.append(dict(variant=lab, day=d, buys=int(m.sum()), pnl=round(float(p[m].sum()), 3)))
    curves[lab] = dict(t=[int(x) for x in ts[out]], c=[float(x) for x in np.cumsum(p)], mints=list(T.mint.values[out]))
R = pd.DataFrame(R); Dd = pd.DataFrame(Dd)
R.to_csv(f'{OUT}/bt_pit{SUF}.csv', index=False); Dd.to_csv(f'{OUT}/bt_days{SUF}.csv', index=False)
json.dump(curves, open(f'{S}/ext/curves{SUF}.json', 'w'))
pd.set_option('display.width', 250)
print(R.to_string(index=False))
print(Dd.pivot(index='variant', columns='day', values='pnl').to_string())
# linked stats
for per, m in (('IS', day < OOS), ('OOS', day >= OOS)):
    x = T[m]
    print(per, 'launches', len(x), 'linked', int(x.linked.sum()), f"({100*x.linked.mean():.2f}%)", 'whale% linked', round(100 * x[x.linked].whale.mean(), 2),
          'not linked', round(100 * x[~x.linked].whale.mean(), 3), 'whale coins linked at create', round(100 * x[x.whale].linked.mean(), 1), 'n', int(x.whale.sum()))
# link age (live feasibility)
la = T[T.linked].lk_age_s
print('link age at create (s): p10 %.0f median %.0f; share older than 5 min %.1f%%, 30 min %.1f%%, 2 h %.1f%%' % (
    la.quantile(.1), la.median(), 100 * (la > 300).mean(), 100 * (la > 1800).mean(), 100 * (la > 7200).mean()))
print('kinds of the linking edge:', collections.Counter(v.split('<')[1].split('>')[0] for v in T[T.linked].lk_via).most_common())
# Satoshi Fake News bait
sat = T[(T.name.str.contains('Satoshi Fake News', case=False, na=False)) & (T.day >= OOS)]
T['selA'] = False; T.loc[selA, 'selA'] = True; T['selC2'] = False; T.loc[selC2, 'selC2'] = True
T['trig_w'] = [','.join(sorted(set(x))) if x else '' for x in trig]
rows = []
for i in sat.index:
    rows.append(dict(mint=T.mint[i], ts=int(ts[i]), day=day[i], dev4=keys[i], ret=round(float(retv[i]), 3) if retv[i] == retv[i] else None, whale=T.w_user[i][:6] if T.whale[i] else '',
                     trig=','.join(sorted({w[:6] for w in trig[i]})) if trig[i] else '', linked=bool(L[i]), via=lk_via[i],
                     trig_same_cluster=same(i) if trig[i] and L[i] else None,
                     **{lab.split()[0]: (T.mint[i] in set(curves[lab]['mints'])) for lab, _, _ in V[:5]}))
SAT = pd.DataFrame(rows); SAT.to_csv(f'{OUT}/satoshi{SUF}.csv', index=False)
if len(SAT):
    print('Satoshi Fake News 5-6 Dec copies', len(SAT), 'whale coins', int((SAT.whale != '').sum()), 'mean ret', round(SAT.ret.mean(), 3))
    for v in ('a', 'b', 'c', 'c2', 'd'):
        b = SAT[SAT[v]]; print(f'  {v}: bought {len(b)}  sum P&L at 0.03 {float((0.03*(b.ret+0.006)-0.0006).sum()):+.3f}')
    print(SAT[['ts', 'dev4', 'ret', 'whale', 'trig', 'linked', 'via', 'trig_same_cluster']].head(12).to_string())
T[['mid', 'mint', 'ts', 'day', 'name', 'dev4', 'creator', 'whale', 'w_user', 'ret', 'secs', 'linked', 'lk_via', 'lk_age_s', 'n_groups', 'selA', 'selC2', 'trig_w']].to_parquet(f'{S}/ext/linked_pit{SUF}.parquet')
json.dump(dict(groups={w: f(w) for w in known}, nwh=dict(nwh.most_common(50)), cover={a: c for a, c in cover.items()}), open(f'{S}/ext/groups{SUF}.json', 'w'))
print('rpc', rpc.STATS)
