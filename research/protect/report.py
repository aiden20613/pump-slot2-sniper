"""Tables from eval.py outputs -> research/protect/{summary.txt, methods.csv, per_day.csv, names.csv, signals.csv}; STAGE file via env STAGE."""
import os, sys, numpy as np, pandas as pd
P = '/root/.hermes/cache/scratch/protect'; O = '/root/aiden-bot/research/protect'
X = pd.read_pickle(f'{P}/res.pkl'); res = X['res']; fire = X['fire']; W = X['W']
T = pd.read_parquet(f'{P}/T_eval.parquet')
def dd(x):
    c = np.cumsum(np.nan_to_num(np.asarray(x, float)))
    return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
def stats(net, act, base, frug, orug, win, m=None):
    if m is None: m = np.ones(len(net), bool)
    net = net[m]; act = act[m]; base = base[m]; frug = frug[m]; orug = orug[m]; win = win[m]
    sk = act == 1; so = act == 2
    return dict(trades=int(m.sum()), net=net.sum(), actual=base.sum(), saved=net.sum() - base.sum(), dd=dd(net), dd_actual=dd(base),
                skip=int(sk.sum()), skip_frug=int((sk & frug).sum()), skip_orug=int((sk & orug).sum()), skip_win=int((sk & win).sum()),
                sold=int(so.sum()), sold_frug=int((so & frug).sum()), sold_orug=int((so & orug).sum()), sold_win=int((so & win).sum()),
                sold_gain=float((net[so] - base[so]).sum()))
base = W.net.to_numpy(); frug = W.frug.to_numpy(bool); orug = W.orug.to_numpy(bool); win = W.win.to_numpy(bool)
tune = W.day.isin(['2026-11-28', '2026-11-29']).to_numpy(); test = (W.day == '2026-11-30').to_numpy()
rows = []
for k, (net, act) in res.items():
    a = stats(net, act, base, frug, orug, win); t1 = stats(net, act, base, frug, orug, win, tune); t2 = stats(net, act, base, frug, orug, win, test)
    rows.append(dict(method=k, **a, tune_net=t1['net'], tune_dd=t1['dd'], test_net=t2['net'], test_dd=t2['dd'], test_saved=t2['saved']))
M = pd.DataFrame(rows)
M['family'] = M.method.str.extract(r'^(\S+ [^|>=<]*?)(?: >=| \d| \||$)')[0].fillna(M.method)
M.to_csv(f'{O}/methods.csv', index=False)
fmt = lambda v: f'{v:+.3f}'
def line(r, w=62):
    return (f"{r.method[:w]:{w}s} {fmt(r.net):>7s} {fmt(r.saved):>7s} {fmt(r.dd):>7s} | skip {r.skip:3d} ({r.skip_frug:3d}F {r.skip_orug:2d}O {r.skip_win:3d}W)"
            f" sold {r.sold:3d} ({r.sold_frug:2d}F {r.sold_orug:2d}O {r.sold_win:3d}W {fmt(r.sold_gain)}) | tune {fmt(r.tune_net)}/{fmt(r.tune_dd)} test {fmt(r.test_net)}/{fmt(r.test_dd)}")
out = []
a = M[M.method.str.startswith('ACTUAL')].iloc[0]
out.append(f'RECORDER WINDOW: real live trades opened 28 Nov 06:56 UTC -> 30 Nov {pd.Timestamp(W.opened.max(), unit="s"):%H:%M} UTC: {len(W)} trades, actual net {a.net:+.3f} SOL, '
           f'max DD {a.dd:+.3f}; rugs (ret<-0.4) {int(W.rug.sum())}: factory {int(W.frug.sum())}, other {int(W.orug.sum())}; winners {int(W.win.sum())}')
out.append('columns: net, saved vs actual, max DD | skipped (F factory rugs, O other rugs, W winners) | sold early (same, gain vs real) | TUNE 28-29 Nov net/DD, TEST 30 Nov net/DD')
S = M.sort_values(['dd', 'net'], ascending=[False, False])
for r in S.itertuples(): out.append(('* ' if r.method in open(f'{P}/choice.txt').read() else '  ') + line(r))
out.append('* = chosen on TUNE (28-29 Nov) per signal group by net/|DD|; TEST = 30 Nov (45 trades, partial day)')
txt = '\n'.join(out)
open(f'{O}/methods_sorted.txt', 'w').write(txt + '\n')
# ---------------- whole live period (A methods)
out2 = []
base_all = T.net.to_numpy(); fa = T.frug.to_numpy(bool); oa = T.orug.to_numpy(bool); wa = T.win.to_numpy(bool)
out2.append(f'WHOLE LIVE F1 PERIOD 24 Nov 03:46 -> 30 Nov: {len(T)} trades, actual {base_all.sum():+.3f} SOL, max DD {dd(base_all):+.3f}, factory rugs {int(fa.sum())}, other rugs {int(oa.sum())}')
pdrows = []
for c, nm in (('A1', 'A1 rug veto P>=0.3'), ('A2_0.3', 'A2 factory detector >=0.3 (s1)'), ('A2_0.1', 'A2 factory detector >=0.1 (s1)')):
    if c not in T: continue
    v = T[c].fillna(False).to_numpy(bool); net = np.where(v, 0, base_all)
    s = stats(net, v.astype(int), base_all, fa, oa, wa)
    sc = T[c + '_scored'].mean() if c + '_scored' in T else (T.a1_src != 'none').mean()
    out2.append(f'{nm:34s} net {s["net"]:+.3f} saved {s["saved"]:+.3f} DD {s["dd"]:+.3f} | skip {s["skip"]} ({s["skip_frug"]}F {s["skip_orug"]}O {s["skip_win"]}W) | scored {sc*100:.0f}% of trades')
    for d, g in T.assign(o=net, v=v).groupby('day'):
        pdrows.append(dict(period='all', method=nm, day=d, trades=len(g), actual=g.net.sum(), net=g.o.sum(), dd_actual=dd(g.net), dd=dd(g.o),
                           frug=int(g.frug.sum()), frug_caught=int((g.v & g.frug).sum()), win_skipped=int((g.v & g.win).sum()),
                           scored=float(g[c + '_scored'].mean()) if c + '_scored' in g else float((g.a1_src != 'none').mean())))
out2.append('A1 source: logged rug_p (shadow, production rug model) for trades from 27 Nov ~18h; research rug classifier seed 1 (research/factory live_rows) before.')
out2.append('A2 s1: 24-27 Nov = research/factory live_rows (seed 1, as reported 29 Nov); 28-29 Nov = rebuilt here (protect/fac); 30 Nov NOT SCORED (no launch export yet) -> trades kept.')
# per-day for the recorder window
CH = [l.split(': ', 1)[1] for l in open(f'{P}/choice.txt').read().strip().split('\n') if not l.startswith('best')]
KEY = ['ACTUAL (live, no change)', 'A1 rug veto P>=0.3', 'A2 factory detector >=0.3 (s1)', 'A2 factory detector >=0.1 (s1)',
       'A2 factory detector >=0.3 (4-seed mean)', 'A2 factory detector >=0.1 (4-seed mean)'] + CH + [m for m in res if ' + TUNE-best' in m]
KEY = [k for k in KEY if k in res]
for k in KEY:
    net, act = res[k]
    for d in sorted(W.day.unique()):
        m = (W.day == d).to_numpy(); s = stats(net, act, base, frug, orug, win, m)
        pdrows.append(dict(period='rec', method=k, day=d, trades=s['trades'], actual=s['actual'], net=s['net'], dd_actual=s['dd_actual'], dd=s['dd'],
                           frug=int(frug[m].sum()), frug_caught=s['skip_frug'] + s['sold_frug'], win_skipped=s['skip_win'] + s['sold_win'], scored=np.nan))
PD = pd.DataFrame(pdrows); PD.to_csv(f'{O}/per_day.csv', index=False)
# ---------------- signals table (coverage / rug share)
sig = []
for k, f in fire.items():
    f = np.asarray(f, float); anyt = np.isfinite(f); caus = f <= W.t_dec.to_numpy()
    sig.append(dict(signal=k, fires=int(anyt.sum()), fires_before_buy=int(caus.sum()),
                    rug_with=W.rug[anyt].mean(), rug_without=W.rug[~anyt].mean(), frug_with=int((anyt & frug).sum()),
                    rug_with_causal=W.rug[caus].mean() if caus.any() else np.nan, net_with=W.net[anyt].sum()))
SG = pd.DataFrame(sig); SG.to_csv(f'{O}/signals.csv', index=False)
cov = {}
Wf = pd.read_parquet(f'{P}/W.parquet')
cov['metadata json before buy'] = Wf.json_causal.mean(); cov['image hash before buy'] = Wf.img_causal.mean(); cov['metadata at all'] = Wf.has_meta.mean()
cov['busy (funding+moves recorded)'] = Wf.busy_rec.mean(); cov['funding before buy'] = Wf.fc_ok.mean() if 'fc_ok' in Wf else 0
cov['funding at all'] = Wf.fl_ok.mean(); cov['moves tx before buy'] = (Wf.moves_first_t <= Wf.t_dec).mean(); cov['moves at all'] = Wf.has_moves.mean()
covtxt = 'COVERAGE (share of window trades): ' + ', '.join(f'{k} {v*100:.0f}%' for k, v in cov.items())
covtxt += f"\nmedian times after create: our buy sent {Wf.t_dec.median():.2f} s, metadata json {Wf.json_t.median():.2f} s, image hash {Wf.img_t.median():.2f} s, funding trace {Wf.fl_t.median():.2f} s, first moves tx {Wf.moves_first_t.median():.2f} s"
# ---------------- names (factory rugs in the window)
nm = []
best = [k for k in KEY if not k.startswith('ACTUAL')]
for key, g in W.groupby('key'):
    if not g.frug.any(): continue
    d = dict(name=g.name.iloc[0], buys=len(g), rugs=int(g.rug.sum()), factory=int(g.frug.sum()), net=g.net.sum())
    idx = g.index.to_numpy()
    for j, k in enumerate(best):
        net, act = res[k]; d[f'm{j}'] = int(((act[idx] > 0) & frug[idx]).sum())
    nm.append(d)
NM = pd.DataFrame(nm).sort_values(['factory', 'net'], ascending=[False, True]); NM.to_csv(f'{O}/names.csv', index=False)
notes = open(f'{P}/notes_eval.txt').read()
full = '\n'.join([txt, '', '\n'.join(out2), '', covtxt, '', 'SIGNALS', SG.round(3).to_string(index=False), '', 'FACTORY NAMES (window)',
                  NM.round(3).to_string(index=False), 'columns m0..: ' + ' ; '.join(f'm{j} = {k}' for j, k in enumerate(best)), '', notes])
open(f'{O}/report_full.txt', 'w').write(full + '\n')
if os.environ.get('STAGE'): open(os.environ['STAGE'], 'w').write(full + '\n')
print(full)
