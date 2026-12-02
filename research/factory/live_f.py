"""REAL live trades check (data-live/trades.jsonl, dry=false, probe=false, last row per id, closed), opened 24 Nov 03:46 -> 28 Nov 23:59 UTC.
Only the option's change is applied to each real trade (live size kept): VETO t -> trade removed if detector P >= t (P of that mint for
the F1 seed's detector; P missing -> kept); NODBL t -> a doubled trade (size >= 0.08) is halved if P >= t. Coins the option would buy
that live did not are not valued. Labels: factory rug / other rug (ret < -0.4) from labels.parquet.
    python live_f.py "OPTION" [...]     names as in STAGE_2.txt (FAC-<det> VETO|NODBL t, or 'F1 + rug veto t')
-> research/factory/live_check.txt, live_names.csv
"""
import json, sys, os, numpy as np, pandas as pd
F = '/root/.hermes/cache/scratch/factory'; O = '/root/aiden-bot/research/factory'
T0 = pd.Timestamp('2026-11-24 03:46', tz='UTC').timestamp(); T1 = pd.Timestamp('2026-11-29 00:00', tz='UTC').timestamp()
TR = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    r = json.loads(l); TR[r['id']] = r
T = pd.DataFrame([dict(id=k, mint=r['mint'], name=r.get('name'), opened=r.get('opened_at'), size=r.get('size_sol'),
                       net=r.get('chain_net_sol', r.get('net_sol')), ret=r.get('ret'), model=r.get('model'))
                  for k, r in TR.items() if r.get('dry') is False and not r.get('probe') and r.get('state') == 'closed'
                  and T0 <= (r.get('opened_at') or 0) < T1]).sort_values('opened').reset_index(drop=True)
T['day'] = pd.to_datetime(T.opened, unit='s', utc=True).dt.strftime('%Y-%m-%d')
T['net'] = T.net.astype(float)
LAB = pd.read_parquet(f'{F}/labels.parquet', columns=['mint', 'lab', 'type']).drop_duplicates('mint').set_index('mint')
T['lab'] = LAB.lab.reindex(T.mint).to_numpy(); T['type'] = LAB.type.reindex(T.mint).to_numpy()
T['frug'] = T.lab == 'factory'; T['orug'] = (T.lab == 'other_rug') | (T.lab.isna() & (T.ret < -0.4))
def dd(x):
    c = np.cumsum(np.nan_to_num(np.asarray(x, float))); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
def prob(opt, seed):
    if opt.startswith('F1 + rug'): f = f'{F}/rc/F1_rcT_s{seed}.parquet'
    else: f = f'{F}/det/{opt.split()[0][4:]}_s{seed}.parquet'
    return pd.read_parquet(f).drop_duplicates('mint').set_index('mint').p.reindex(T.mint).to_numpy()
def apply(opt, seed):
    comb = opt.endswith('+rug0.3'); o2 = opt.replace(' +rug0.3', '')
    t = float(o2.split()[-1]); p = np.nan_to_num(prob(o2, seed), nan=0.0); hi = p >= t
    if comb: hi = hi | (np.nan_to_num(prob('F1 + rug veto 0.3', seed), nan=0.0) >= 0.3)
    if 'NODBL' in opt: return np.where(hi & (T['size'].to_numpy() >= 0.08), 0.5, 1.0)
    return np.where(hi, 0.0, 1.0)
out = [f'REAL live trades 24 Nov 03:46 -> 28 Nov 23:59 UTC: {len(T)} closed, actual net {T.net.sum():+.3f} SOL, max DD {dd(T.net):+.3f}, '
       f'rugs {int((T.ret < -0.4).sum())} (factory {int(T.frug.sum())}, other {int(T.orug.sum())}), label coverage {T.lab.notna().mean()*100:.1f}%']
per_day_rows = []
names = []
for opt in sys.argv[1:]:
    for seeds in ((1,), (1, 2, 3, 4)):
        fs = np.array([apply(opt, s) for s in seeds]); f = fs.mean(0); net = T.net.to_numpy() * f
        sk = f < 0.5
        out.append(f'{opt:30s} seeds {",".join(map(str, seeds)):7s}: net {net.sum():+.3f} SOL (actual {T.net.sum():+.3f}), max DD {dd(net):+.3f} (actual {dd(T.net):+.3f}) | '
                   f'skipped {int(sk.sum())}: factory rugs {int((sk & T.frug).sum())} / other rugs {int((sk & T.orug).sum())} / winners {int((sk & (T.net > 0)).sum())} '
                   f'(their real net {T.net[sk].sum():+.3f})')
        if seeds == (1,):
            for d, g in T.assign(f=f, onet=net).groupby('day'):
                s_ = g.f < 0.5
                per_day_rows.append(dict(option=opt, day=d, live_buys=len(g), actual=round(g.net.sum(), 3), option_net=round(g.onet.sum(), 3),
                                         dd_actual=round(dd(g.net), 3), dd_option=round(dd(g.onet), 3), fac_rugs=int(g.frug.sum()), fac_avoided=int((s_ & g.frug).sum()),
                                         oth_rugs=int(g.orug.sum()), oth_avoided=int((s_ & g.orug).sum()), winners_missed=int((s_ & (g.net > 0)).sum()),
                                         missed_sol=round(g.net[s_ & (g.net > 0)].sum(), 3)))
            nm = T.assign(skip=sk, onet=net, key=T.name.fillna('').str.lower().str.replace(r'[^a-z0-9]', '', regex=True))
            names.append(nm.assign(option=opt))
PD = pd.DataFrame(per_day_rows)
out.append(PD.to_string(index=False))
N = pd.concat(names)
N.to_parquet(f'{O}/live_rows.parquet')
for opt, g in N.groupby('option'):
    fr = g[g.frug]
    tab = fr.groupby('key').agg(buys=('id', 'size'), net=('net', 'sum'), vetoed=('skip', 'sum'), net_after=('onet', 'sum')).sort_values('net')
    allk = g[g.key.isin(tab.index)].groupby('key').agg(all_buys=('id', 'size'), all_net=('net', 'sum'), all_vetoed=('skip', 'sum'), all_net_after=('onet', 'sum'))
    tab = tab.join(allk).round(3)
    tab.to_csv(f'{O}/live_names_{opt.replace(" ", "_")}.csv')
    out.append(f'factory-rug names among live buys, option {opt} (seed 1): {len(tab)} names'); out.append(tab.head(25).to_string())
txt = '\n'.join(out); print(txt); open(f'{O}/live_check.txt', 'w').write(txt + '\n')
