"""Real live trades check: apply an option's decisions to Aiden's REAL live trades (data-live/trades.jsonl, dry=false, probe=false,
last row per id, closed) opened 24 Nov 03:46 -> 27 Nov 23:59 UTC.
Per live coin: kept if the option buys it (pick of the option's model with the option's veto); real net x (option tier / same-seed F1 tier) - the live size is kept, only the option's change is applied. Coins the option buys that live did not are NOT counted (no real fill);
their count and backtest SOL are shown separately. Seed 1 (= production seed) and the 4-seed majority/mean.
    python live.py "OPTION NAME" [...]   (names as in table.txt)
"""
import json, os, sys, glob, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/traces')
from wf import S
O = '/root/aiden-bot/research/traces'; RW = '/root/aiden-bot/research/rugwave/scores'
MULT = np.array([0.5, 1, 1, 1, 2]); LIVE = np.array([0.0065, 0.0155, 0.0292, 0.0549])
T0 = pd.Timestamp('2026-11-24 03:46', tz='UTC').timestamp(); T1 = pd.Timestamp('2026-11-28 00:00', tz='UTC').timestamp()
DAYS = ['2026-11-24', '2026-11-25', '2026-11-26', '2026-11-27']
TR = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    r = json.loads(l); TR[r['id']] = r
T = pd.DataFrame([dict(id=k, mint=r['mint'], name=r.get('name'), opened=r.get('opened_at'), size=r.get('size_sol'),
                       net=r.get('chain_net_sol', r.get('net_sol')), ret=r.get('ret'), model=r.get('model'), score=r.get('score'), cut=r.get('cutoff'))
                  for k, r in TR.items() if r.get('dry') is False and not r.get('probe') and r.get('state') == 'closed'
                  and T0 <= (r.get('opened_at') or 0) < T1]).sort_values('opened').reset_index(drop=True)
T['day'] = pd.to_datetime(T.opened, unit='s', utc=True).dt.strftime('%Y-%m-%d')
T['net'] = T.net.astype(float)
def dd(x):
    c = np.cumsum(np.nan_to_num(np.asarray(x, float))); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
EDGE = json.load(open(f'{O}/edges.json')) if os.path.exists(f'{O}/edges.json') else {}
def scores(var, seed):
    fl = [pd.read_parquet(f'{RW}/F1_s{seed}_{d}.parquet' if (var == 'F1' and d <= '2026-11-25') else f'{S}/scores/{var}_s{seed}_{d}.parquet') for d in DAYS]
    return pd.concat(fl).drop_duplicates('mint').set_index('mint')
def decide(opt, seed):
    """-> Series mint -> multiplier (0 = not bought) for live mints, plus option-only picks count."""
    var = 'A' if opt.startswith('A') else 'F1'
    if opt.startswith('A-') or opt.startswith('F1+'): var = opt.split()[0]
    Sc = scores(var, seed)
    E = LIVE if (var == 'F1' or 'live edges' in opt) else np.array(EDGE[var])
    m = Sc.reindex(T.mint); pick = (m.s >= m.cut).to_numpy()
    mult = MULT[np.searchsorted(E, (m.s - m.cut).fillna(-9).to_numpy(), 'left')].astype(float)
    if ' rug' in opt:
        src = var; vn = 'rc0' if 'no traces' in opt else 'rcT'; mode = 'VETO' if 'VETO' in opt else 'NODBL'; t = float(opt.split()[-1])
        p = pd.read_parquet(f'{S}/rc/{src}_{vn}_s{seed}.parquet').drop_duplicates('mint').set_index('mint').p.reindex(T.mint).fillna(0).to_numpy()
        if mode == 'VETO': pick = pick & (p < t)
        else: mult = np.where(p >= t, np.minimum(mult, 1), mult)
    allp = Sc[Sc.s >= Sc.cut]; extra = int((~allp.index.isin(set(T.mint))).sum())
    return np.where(pick, mult, 0.0), extra
out = []
live_mult = (T['size'] / 0.0425).to_numpy()
out.append(f'REAL live trades {pd.Timestamp(T0, unit="s")} -> 27 Nov 23:59 UTC: {len(T)} closed, models {T.model.value_counts().to_dict()}, '
           f'actual net {T.net.sum():+.3f} SOL, max DD {dd(T.net):+.3f}, rugs {int((T.ret < -0.4).sum())}')
out.append('seed 1 check: F1 replay buys %.1f%% of live coins' % (100 * (decide('F1 (live)', 1)[0] > 0).mean()))
for opt in sys.argv[1:]:
    for seeds in ((1,), (1, 2, 3, 4)):
        nets = []; kept = []; ex = []
        for s in seeds:
            mu, extra = decide(opt, s); mb, _ = decide('F1 (live)', s)
            den = np.where(mb > 0, mb, live_mult)          # change relative to the same seed's F1 decision (live size kept)
            f = mu / den; nets.append(T.net.to_numpy() * f); kept.append(mu > 0); ex.append(extra)
        net = np.mean(nets, axis=0)
        k = np.mean(kept, axis=0)
        sk = T[k < 0.5]
        out.append(f'{opt:40s} seeds {",".join(map(str, seeds)):7s}: net {net.sum():+.3f} SOL, max DD {dd(net):+.3f} | live coins kept {k.mean()*100:4.1f}%, '
                   f'skipped {len(sk)} (their real net {sk.net.sum():+.3f}, rugs {int((sk.ret < -0.4).sum())}) | option-only picks not valued: {np.mean(ex):.0f}')
        if seeds == (1,):
            dn = pd.Series(net).groupby(T.day.values).sum().round(3).to_dict(); da = T.groupby('day').net.sum().round(3).to_dict()
            out.append(f'    per day option {dn} | actual {da}')
print('\n'.join(out)); open(f'{O}/live_check.txt', 'a').write('\n'.join(out) + '\n')
