"""REAL live trades: what each veto would have done (both legs dropped), 26 Nov 00:00 -> now (scored to 2 Dec ~11:57 UTC).
OFF = real legs (dry=false, probe=false, last row per id, chain_net_sol) + the coins the live factory model vetoed while ON
(1 Dec 16:12:35 -> 2 Dec 10:41) valued at would-be (data/outcomes.jsonl ret, tier size; 2nd leg flat 0.0425 if fp agreed and purple
was on, i.e. after 2 Dec 03:57:49; no impact cost). Each rule = OFF minus coins with P >= thr. P = research walk-forward per seed
(nightly / hourly files), and 'live nightly' = the live bot's own logged fac_p (since 1 Dec 16:26).
-> real.txt, real_legs.parquet"""
import json, glob, os, time, numpy as np, pandas as pd
R = '/root/aiden-bot/research/fastrug'; C = f'{R}/cache'
S0 = 1796083200   # 26 Nov 00:00? (computed below)
S0 = int(pd.Timestamp('2026-11-26', tz='UTC').timestamp())
SF = 1796141555; FOFF = int(pd.Timestamp('2026-12-02 10:41', tz='UTC').timestamp()); ST = 1796183869; E1 = 1796169600
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if (d.get('at') or 0) >= S0 and d.get('want'): D[d['mint']] = d
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= SF - 300: O[o['mint']] = o
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe'): T[t['id']] = t
mult = [.5, 1, 1, 1, 2]; edges = [0.0065, 0.0155, 0.0292, 0.0549]
size = lambda d: 0.0425 * mult[sum(1 for e in edges if d['score'] - d['cut'] > e)]
rows = []
for t in T.values():
    if t['opened_at'] < S0 or t['state'] not in ('closed', 'failed', 'stranded'): continue
    net = t.get('chain_net_sol'); net = t.get('net_sol') if net is None else net
    rows.append(dict(mint=t['mint'], name=t.get('name'), at=t['opened_at'], net=net or 0.0, ret=t.get('ret'), leg=(t.get('stack') or {}).get('leg', 1), src='real'))
nv = 0
for m, d in D.items():
    if not (SF <= d['at'] < FOFF) or 'factory model' not in str(d.get('why')) or m not in O: continue
    r = O[m]['ret']; nv += 1
    rows.append(dict(mint=m, name=d.get('name'), at=d['at'], net=size(d) * (r + 0.006) - 0.0006, ret=r, leg=1, src='vetoed'))
    if d['at'] >= ST and (d.get('fp_score') or -9) >= (d.get('fp_cut_q98') or 9):
        rows.append(dict(mint=m, name=d.get('name'), at=d['at'] + 1e-3, net=0.0425 * (r + 0.006) - 0.0006, ret=r, leg=2, src='vetoed'))
X = pd.DataFrame(rows).sort_values('at').reset_index(drop=True)
X['rug'] = X.ret.fillna(0) < -0.4; X['win'] = X.ret.fillna(0) > 0.2
X['p_live'] = X.mint.map(lambda m: D.get(m, {}).get('fac_p'))
VARS = os.environ.get('VARS', 'OLD_N_none,OLD_H_none,GEN_H_hl24').split(',')
SEEDS = [1, 2]
for v in VARS:
    for s in SEEDS:
        fl = sorted(glob.glob(f'{C}/hr/{v}_s{s}_*.parquet'))
        if fl:
            P = pd.concat([pd.read_parquet(f, columns=['mint', 'p']) for f in fl]).drop_duplicates('mint').set_index('mint').p
            X[f'p_{v}_s{s}'] = P.reindex(X.mint).to_numpy()
X.to_parquet(f'{R}/real_legs.parquet')
def dd(x):
    c = np.cumsum(x); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
NAMES = {'OLD_N_none': 'factory model NIGHTLY (as live)', 'OLD_H_none': 'factory model HOURLY', 'GEN_H_hl24': 'any-rug model HOURLY (hl 24h)'}
out = [time.strftime('REAL trades, written %d %b %H:%M UTC', time.gmtime()) + f'; live-vetoed coins added at would-be: {nv}; legs {len(X)}']
pr = lambda s: (print(s), out.append(s))
for wn, a in (('26 Nov 00:00 -> now', S0), ('since 1 Dec 16:12 (detector went live)', SF), ('2 Dec 00:00 -> now', E1)):
    W = X[X['at'] >= a].reset_index(drop=True)
    act = W[W.src == 'real']
    pr(f'\n== {wn}: {len(W)} legs ({int(W.rug.sum())} rug legs); unscored by research models (after 11:57 / no row): {int(W[f"p_OLD_H_none_s1"].isna().sum()) if "p_OLD_H_none_s1" in W else "?"}')
    pr(f"{'rule':38s} {'net':>7s} {'maxDD':>7s} {'saved':>7s} {'legsSkip':>8s} {'rugSkip':>7s} {'winSkip':>7s}")
    off = W.net.sum()
    pr(f"{'OFF (no detector)':38s} {off:+7.3f} {dd(W.net.to_numpy()):+7.3f} {0:+7.3f} {0:8d} {0:7d} {0:7d}")
    pr(f"{'actual as traded':38s} {act.net.sum():+7.3f} {dd(act.net.to_numpy()):+7.3f} {act.net.sum()-off:+7.3f}")
    for v in ['live'] + VARS:
        for th in (0.2, 0.3):
            res = []
            for s in ([None] if v == 'live' else SEEDS):
                col = 'p_live' if v == 'live' else f'p_{v}_s{s}'
                if col not in W: continue
                if v == 'live' and a < SF: continue
                sk = (W[col].fillna(0) >= th).to_numpy(); k = W[~sk]; x = W[sk]
                res.append((k.net.sum(), dd(k.net.to_numpy()), len(x), int(x.rug.sum()), int(x.win.sum())))
            if not res: continue
            r = np.mean(np.array(res, float), axis=0)
            nm = ('factory model NIGHTLY, live fac_p' if v == 'live' else NAMES.get(v, v)) + f' {th}'
            pr(f"{nm:38s} {r[0]:+7.3f} {r[1]:+7.3f} {r[0]-off:+7.3f} {r[2]:8.1f} {r[3]:7.1f} {r[4]:7.1f}" + ('' if len(res) == 1 else f"   seeds net {res[0][0]:+.3f}/{res[1][0]:+.3f} DD {res[0][1]:+.3f}/{res[1][1]:+.3f}"))
open(f'{R}/real.txt', 'w').write('\n'.join(out) + '\n')
