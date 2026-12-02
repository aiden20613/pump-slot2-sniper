"""Tables for the early-warning backtest. usage: report.py [OUTFILE]"""
import sys, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/earlywarn'
E = pd.read_parquet(f'{S}/events.parquet'); R = pd.read_parquet(f'{S}/res.parquet')
out = sys.argv[1] if len(sys.argv) > 1 else f'{S}/report.txt'
L = []
p = lambda *a: L.append(' '.join(str(x) for x in a))
N = E.groupby('cls').size().to_dict()
ok = E[E.complete & E.have]
okid = set(ok.id)
p('coverage (complete RPC fetch, buy..sale):', {c: f'{int((ok.cls == c).sum())}/{N[c]}' for c in ('rug', 'win', 'flat')})
p('non-curve txs fetched per trade (median):', ok.groupby('cls').n_cand.median().to_dict(), '| pump txs missing from relay:', int(ok.n_pump_missing.sum()))
for c in ('rug', 'win', 'flat'):
    x = ok[ok.cls == c]
    if not len(x): continue
    p(f'{c}: any token transfer between our buy and sale {100 * (x.n_xf > 0).mean():.0f}%, to a wallet that never bought {100 * (x.n_xf_new > 0).mean():.0f}%, '
      f'no transfer at all {100 * (x.n_xf == 0).mean():.0f}%, closeAccount seen {100 * (x.closes > 0).mean():.0f}% | BEFORE our buy (slot < buy slot): '
      f'any transfer {100 * (x.n_xf_pre > 0).mean():.0f}%, to a never-bought wallet {100 * x.pre_W1.mean():.0f}%, >=1% supply {100 * x.pre_W2_1.mean():.0f}%, '
      f'from creator/slot0-1 buyer {100 * x.pre_W3.mean():.0f}% | no transfer at all from launch to sale {100 * ((x.n_xf == 0) & (x.n_xf_pre == 0)).mean():.0f}% | post-buy list truncated at 40 {100 * x.trunc.mean():.0f}%')
# full-population actual
T = R[(R.rule == 'W1') & (R.d == 1)][['id', 'cls', 'size', 'net', 'ret', 'closed_at']].sort_values('closed_at').reset_index(drop=True)
def mdd(v):
    c = np.cumsum(v); pk = np.maximum.accumulate(np.concatenate([[0], c]))[1:]
    return float((c - pk).min())
act_net = T.net.sum(); act_dd = mdd(T.net.to_numpy())
p(f'actual (all {len(T)} closed live trades): net {act_net:+.3f} SOL, max DD {act_dd:.3f} SOL')
rng = np.random.default_rng(1)
rows = []
for (rule, d), g in R.groupby(['rule', 'd'], sort=False):
    g = g[g.id.isin(okid)].copy(); g['dl'] = g.net_w - g.net
    row = dict(rule=rule, d=d)
    for c in ('rug', 'win', 'flat'):
        x = g[g.cls == c]
        row[f'{c}_n'] = len(x); row[f'{c}_fire'] = int(x.fired.sum()); row[f'{c}_used'] = int(x.used.sum())
        row[f'{c}_dsol'] = x.dl.sum(); row[f'{c}_better'] = int((x.dl > 1e-9).sum()); row[f'{c}_worse'] = int((x.dl < -1e-9).sum())
    xr = g[(g.cls == 'rug') & g.used]
    row['rug_before_dump'] = int((xr.before_dump == True).sum())
    # scaled to all live trades
    sc = {c: (N[c] / row[f'{c}_n'] if row[f'{c}_n'] else np.nan) for c in ('rug', 'win', 'flat')}
    row['dnet_scaled'] = sum(row[f'{c}_dsol'] * sc[c] for c in ('rug', 'win', 'flat'))
    # max DD by imputation: trades not fetched get the delta-ret of a random fetched trade of the same class (x own size)
    dret = {c: (g[g.cls == c].dl / g[g.cls == c]['size']).to_numpy() for c in ('rug', 'win', 'flat')}
    known = g.set_index('id').dl.to_dict()
    dds = []; nets = []
    for it in range(200):
        v = T.net.to_numpy().copy()
        for i, rr in enumerate(T.itertuples()):
            if rr.id in known: v[i] += known[rr.id]
            elif len(dret[rr.cls]): v[i] += rng.choice(dret[rr.cls]) * rr.size
        dds.append(mdd(v)); nets.append(v.sum())
    row['net_imp'] = np.median(nets); row['dd_imp'] = np.median(dds); row['dd_lo'] = np.percentile(dds, 10); row['dd_hi'] = np.percentile(dds, 90)
    rows.append(row)
Q = pd.DataFrame(rows); Q.to_csv(f'{S}/table.csv', index=False)
p('')
p('rule  d | rugs fired/sold-early/better  SOL saved | winners sold-early  SOL lost | flat sold-early dSOL | sample dSOL | all-trades est: net (actual %+.3f)  maxDD (actual %.3f)' % (act_net, act_dd))
for r in Q.itertuples():
    p(f'{r.rule:7s} {r.d} | {r.rug_fire:3d}/{r.rug_used:3d}/{r.rug_better:3d} of {r.rug_n} {r.rug_dsol:+.3f} | {r.win_used:3d} of {r.win_n} {r.win_dsol:+.3f} | '
      f'{r.flat_used:3d} of {r.flat_n} {r.flat_dsol:+.3f} | {r.rug_dsol + r.win_dsol + r.flat_dsol:+.3f} | {act_net + r.dnet_scaled:+.3f} '
      f'{r.dd_imp:.3f} [{r.dd_lo:.3f}..{r.dd_hi:.3f}] | rug sale before dump {r.rug_before_dump}')
# timing of W1 vs dump on rugs
x = ok[ok.cls == 'rug']
for k in ('W1', 'W3', 'W4'):
    f = x[f'f_{k}']
    has = f.notna(); dmp = x.dump_slot
    lead = (dmp - f)[has & dmp.notna()]
    p(f'rugs, {k}: fires before our real sale {int(has.sum())}/{len(x)}; lead to dump start (slots) median {lead.median() if len(lead) else float("nan")}, '
      f'>=2 slots early {int((lead >= 2).sum())}, >=6 slots (~1.3 s) {int((lead >= 6).sum())}, fires at/after dump start {int((lead <= 0).sum())}')
x = ok[ok.cls == 'rug']
p(f'rugs: dump start (first trade <= -20% of entry) slots after our buy: median {float((x.dump_slot - x.buy_slot).median())}, '
  f'within 1 slot {int(((x.dump_slot - x.buy_slot) <= 1).sum())}, within 3 {int(((x.dump_slot - x.buy_slot) <= 3).sum())}, of {len(x)}')
open(out, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
L2 = []
for rule in ('W1', 'W3', 'W4', 'W1p', 'W1p|W4'):
    for d in (1, 3):
        g = R[(R.rule == rule) & (R.d == d) & R.id.isin(okid) & (R.cls == 'rug')]
        n = len(g); nf = int((~g.fired).sum()); late = int((g.fired & ~g.used).sum()); used = int(g.used.sum())
        bd = int((g.used & (g.before_dump == True)).sum())
        L2.append(f'{rule} d={d}: rugs {n}: no warning before our real exit {nf} ({100*nf/n:.0f}%), warning too late (stop already hit / dump started first) {late} ({100*late/n:.0f}%), sold early {used} ({100*used/n:.0f}%), of which before the dump start {bd}')
x = ok[ok.cls == 'rug']
pw = x[x.pre_W1]
L2.append(f'rugs with a never-bought-wallet transfer BEFORE our buy: {len(pw)}/{len(x)}; their dump start, slots after our buy: median {float((pw.dump_slot - pw.buy_slot).median())}, '
          f'p25 {float((pw.dump_slot - pw.buy_slot).quantile(.25))}, within 2 slots {int(((pw.dump_slot - pw.buy_slot) <= 2).sum())}')
for c in ('rug', 'win', 'flat'):
    y = ok[ok.cls == c]
    if len(y): L2.append(f'{c}: share with pre-buy new-wallet transfer {100*y.pre_W1.mean():.0f}%, with creator curve sell before our exit {100*y.f_W4.notna().mean():.0f}% (n={len(y)})')
open(out, 'a').write('\n'.join(L2) + '\n'); print('\n'.join(L2))
L3 = ['', 'robustness (d=1; SKIP d=0): scaled all-trades dSOL vs actual, by UTC day, and 90% bootstrap interval (resampling fetched trades within class)']
R['day'] = pd.to_datetime(R.opened_at, unit='s').dt.strftime('%m-%d')
for rule in ('W1', 'W3', 'W4', 'W2_0.5p', 'W2_1p', 'W2_2p', 'W1p', 'W1p|W4', 'W2_1p|W4', 'SKIP_W1', 'SKIP_W2_0.5', 'SKIP_W2_1', 'SKIP_W2_2', 'SKIP_W3'):
    d = 0 if rule.startswith('SKIP') else 1
    g = R[(R.rule == rule) & (R.d == d) & R.id.isin(okid)].copy()
    if not len(g): continue
    g['dl'] = g.net_w - g.net
    sc = {c: N[c] / max(1, (g.cls == c).sum()) for c in ('rug', 'win', 'flat')}
    g['w'] = g.cls.map(sc)
    byday = (g.dl * g.w).groupby(g.day).sum()
    bs = []
    arr = {c: g[g.cls == c].dl.to_numpy() for c in sc}
    for it in range(2000):
        bs.append(sum(rng.choice(arr[c], len(arr[c])).sum() * sc[c] for c in sc if len(arr[c])))
    L3.append(f'{rule:9s} total {float((g.dl * g.w).sum()):+.3f} [{np.percentile(bs, 5):+.3f}..{np.percentile(bs, 95):+.3f}] | ' + ' '.join(f'{k} {v:+.3f}' for k, v in byday.items()))
open(out, 'a').write('\n'.join(L3) + '\n'); print('\n'.join(L3))
