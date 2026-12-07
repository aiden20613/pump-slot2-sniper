"""Live window since the factory model went ON (1 Dec 16:12:35 UTC) -> now, with the LIVE detector's own logged fac_p (old model):
OFF = real bought legs + coins the live model vetoed valued from data/outcomes.jsonl (leg 1 at tier size; leg 2 = flat 0.0425 at the
same ret when fp agreed and purple was on, i.e. after 2 Dec 03:57:49; no impact cost); each threshold = OFF minus coins with fac_p >= thr.
-> livewin.txt"""
import json, time, numpy as np, pandas as pd
R = '/root/aiden-bot/research/fac2'
SF = 1796141555; ST = 1796183869
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if (d.get('at') or 0) >= SF and d.get('want'): D[d['mint']] = d
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= SF - 300: O[o['mint']] = o
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and t['opened_at'] >= SF and t['state'] in ('closed', 'failed', 'stranded'): T[t['id']] = t
mult = [.5, 1, 1, 1, 2]; edges = [0.0065, 0.0155, 0.0292, 0.0549]
size = lambda d: 0.0425 * mult[sum(1 for e in edges if d['score'] - d['cut'] > e)]
rows = []
for t in T.values():
    net = t.get('chain_net_sol'); net = t.get('net_sol') if net is None else net
    d = D.get(t['mint'], {})
    rows.append(dict(mint=t['mint'], at=t['opened_at'], net=net or 0, ret=t.get('ret'), leg=(t.get('stack') or {}).get('leg', 1), p=d.get('fac_p'), src='real', name=t.get('name')))
for m, d in D.items():
    if 'factory model' not in str(d.get('why')) or m not in O: continue
    r = O[m]['ret']
    rows.append(dict(mint=m, at=d['at'], net=size(d) * (r + 0.006) - 0.0006, ret=r, leg=1, p=d.get('fac_p'), src='vetoed', name=d.get('name')))
    if d['at'] >= ST and (d.get('fp_score') or -9) >= (d.get('fp_cut_q98') or 9):
        rows.append(dict(mint=m, at=d['at'] + 1e-3, net=0.0425 * (r + 0.006) - 0.0006, ret=r, leg=2, p=d.get('fac_p'), src='vetoed', name=d.get('name')))
X = pd.DataFrame(rows).sort_values('at').reset_index(drop=True)
X['rug'] = X.ret.fillna(0) < -0.4
def dd(x):
    c = np.cumsum(x); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
out = [time.strftime('live window 1 Dec 16:12 -> %d %b %H:%M UTC', time.gmtime()) + f'  ({(time.time()-SF)/3600:.1f} h), legs incl. would-be of live-vetoed coins: {len(X)}, fac_p missing {X.p.isna().sum()}']
out.append(f"{'rule (live fac_p)':22s} {'net':>7s} {'maxDD':>7s} {'legs':>5s} {'skip':>5s} {'skipRug':>7s} {'skipSOL':>8s}")
for nm, th in (('OFF', None), ('skip P>=0.5', .5), ('skip P>=0.4', .4), ('skip P>=0.3', .3), ('skip P>=0.2', .2), ('skip P>=0.15', .15), ('skip P>=0.1', .1)):
    keep = np.ones(len(X), bool) if th is None else ~(X.p.fillna(0) >= th).to_numpy()
    k = X[keep]; s = X[~keep]
    out.append(f"{nm:22s} {k.net.sum():+7.3f} {dd(k.net.to_numpy()):+7.3f} {len(k):5d} {len(s):5d} {int(s.rug.sum()):7d} {s.net.sum():+8.3f}")
act = X[X.src == 'real']; out.append(f"{'actual (as traded)':22s} {act.net.sum():+7.3f} {dd(act.net.to_numpy()):+7.3f} {len(act):5d}")
b = pd.cut(X.p, [0, .1, .2, .3, .4, 1.01], right=False)
g = X[X.leg == 1].groupby(pd.cut(X[X.leg == 1].p, [0, .1, .2, .3, .4, 1.01], right=False), observed=True).agg(n=('ret', 'size'), rug=('rug', 'mean'), mean_ret=('ret', 'mean'), sol=('net', 'sum'))
out.append('\nlive picks by fac_p bin (leg 1):\n' + g.round(3).to_string())
txt = '\n'.join(out); print(txt); open(f'{R}/livewin.txt', 'w').write(txt + '\n')
