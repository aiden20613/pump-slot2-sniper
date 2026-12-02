import glob, json, re
from collections import Counter
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

O = '/root/.hermes/cache/scratch/slow'
pd.set_option('display.width', 250)
L = pd.read_parquet(f'{O}/launches.parquet')
R = pd.read_parquet(f'{O}/agg.parquet')
D = L.merge(R, on='mid', how='left')
D['max_rs'] = D.max_rs.fillna(0)
out = []


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    out.append(s)


# ---------- groups ----------
reach = D.t25.notna()
D['grp'] = 'dead'
D.loc[reach, 'grp'] = 'mid'
D.loc[reach & ((D.t25 <= 120) | (D.js25 > 0.5)), 'grp'] = 'fast'
D.loc[reach & (D.t25 >= 600) & (D.js25 <= 0.25), 'grp'] = 'slow'
D['slow'] = (D.grp == 'slow').astype(int)
D['slow50'] = (D.t50.notna() & (D.t50 >= 600) & (D.js50 <= 0.25)).astype(int)
D['slowgrad'] = (D.tgrad.notna() & (D.tgrad >= 600) & (D.jsgrad <= 0.25)).astype(int)
D['grad'] = D.tgrad.notna().astype(int)
P('== COUNTS ==')
ct = pd.crosstab(D.day, D.grp, margins=True)
P(ct.to_string())
P((pd.crosstab(D.day, D.grp, normalize='index') * 100).round(2).to_string())
g = D.groupby('grp')
P('reached 50 / graduated, by group:')
P(g.agg(n=('mid', 'size'), r50=('t50', lambda x: x.notna().sum()), grad=('grad', 'sum'),
        med_t25_min=('t25', lambda x: x.median() / 60), med_t50_min=('t50', lambda x: x.median() / 60),
        med_tgrad_min=('tgrad', lambda x: x.median() / 60), med_js25=('js25', 'median')).round(2).to_string())
P('slow defined at 50 SOL:', D.slow50.sum(), ' slow at graduation:', D.slowgrad.sum(), ' all grads:', D.grad.sum())
P('slow25 that are also slow50:', (D.slow & D.slow50).sum(), ' slow25 that graduated:', D[D.slow == 1].grad.sum())
P('launches with no recorded trade:', D.n_tr.isna().sum())

# ---------- features ----------
D['dt'] = pd.to_datetime(D.ts, unit='s', utc=True)
D['hr'] = D.dt.dt.hour
feats = ['dev_sol', 's_buy_sol', 's_rsr_sol', 'n_buyers01', 'max_buy', 'w_known', 'w_mean', 'cr_prev', 'cr_prev_ret',
         'k_full_n6h', 'k_full_ret6h', 'k_full_crash6h', 'nm_prev', 'cp_n_1h', 'th_n_1h', 'name_len', 'creator_sold_by_s1',
         'ub_60', 'nb_60', 'ns_60', 'rep_60', 'ub_300', 'nb_300', 'ns_300', 'rep_300', 'bsol_300', 'ssol_300', 'rs_300', 'mx_60']
P('\n== MEDIANS (mean for 0/1) by group ==')
M = D.groupby('grp')[feats].median().T
M['slow_vs_rest'] = D[D.slow == 1][feats].median().values
M['rest'] = D[D.slow == 0][feats].median().values
P(M.round(3).to_string())
P('\nmeans:')
P(D.groupby('grp')[['dev_sol', 's_buy_sol', 'n_buyers01', 'w_known', 'cr_prev', 'ub_60', 'ub_300']].mean().round(3).T.to_string())
P('share w_known>0:', D.groupby('grp').w_known.apply(lambda x: (x > 0).mean()).round(3).to_dict())
P('share cr_prev==0 (new creator):', D.groupby('grp').cr_prev.apply(lambda x: (x.fillna(0) == 0).mean()).round(3).to_dict())
P('share dev_sol==0:', D.groupby('grp').dev_sol.apply(lambda x: (x == 0).mean()).round(3).to_dict())


def buckets(col, bins, labels=None):
    b = pd.cut(D[col], bins, include_lowest=True, right=False)
    t = D.groupby(b, observed=True).agg(n=('mid', 'size'), slow_pct=('slow', 'mean'),
                                        fast_pct=('grp', lambda x: (x == 'fast').mean()),
                                        dead_pct=('grp', lambda x: (x == 'dead').mean()))
    t['share_of_slow'] = D.groupby(b, observed=True).slow.sum() / D.slow.sum()
    t[['slow_pct', 'fast_pct', 'dead_pct', 'share_of_slow']] *= 100
    P(f'\n-- {col} buckets --')
    P(t.round(2).to_string())


P(f'\n== BUCKETS (base slow rate {D.slow.mean()*100:.2f}%) ==')
buckets('dev_sol', [0, 1e-9, 0.5, 1.01, 2, 5, 1e9])
buckets('s_buy_sol', [0, 1e-9, 0.5, 2, 5, 10, 20, 1e9])
buckets('n_buyers01', [0, 1, 2, 4, 7, 11, 1e9])
buckets('max_buy', [0, 1e-9, 0.5, 1, 2, 5, 1e9])
buckets('w_known', [0, 1, 2, 4, 1e9])
buckets('cr_prev', [0, 1, 2, 5, 20, 1e9])
buckets('ub_60', [0, 2, 5, 10, 20, 40, 1e9])
buckets('ub_300', [0, 2, 5, 10, 20, 40, 80, 1e9])
buckets('hr', [0, 4, 8, 12, 16, 20, 24])
# w_mean only where known
k = D[D.w_known > 0]
P('\nw_mean (known only) median by grp:', k.groupby('grp').w_mean.median().round(4).to_dict())
P('cr_prev_ret (cr_prev>0) median by grp:', D[D.cr_prev > 0].groupby('grp').cr_prev_ret.median().round(4).to_dict())
P('k_full_ret6h (n6h>0) median by grp:', D[D.k_full_n6h > 0].groupby('grp').k_full_ret6h.median().round(4).to_dict())

# creator had an earlier slow grower in the window (known by then: t25 reached before this launch)
D = D.sort_values('ts').reset_index(drop=True)
seen = {}
prev_slow = np.zeros(len(D), int)
cr_n = np.zeros(len(D), int)
cnt = Counter()
ev = sorted([(r.ts + r.t25, r.creator) for r in D[D.slow == 1].itertuples()])
j = 0
known = Counter()
for i, r in enumerate(D[['ts', 'creator']].itertuples(index=False)):
    while j < len(ev) and ev[j][0] <= r.ts:
        known[ev[j][1]] += 1
        j += 1
    prev_slow[i] = known[r.creator]
    cr_n[i] = cnt[r.creator]
    cnt[r.creator] += 1
D['cr_prev_slow'] = prev_slow
D['cr_n_win'] = cr_n
P('\nshare with creator who already had a slow grower (in window):', D.groupby('grp').cr_prev_slow.apply(lambda x: (x > 0).mean()).round(4).to_dict())
P('slow rate if creator had prior slow:', round(D[D.cr_prev_slow > 0].slow.mean() * 100, 2), '% n=', (D.cr_prev_slow > 0).sum())
P('distinct creators among slow:', D[D.slow == 1].creator.nunique(), 'of', D.slow.sum())

# names
def words(s):
    return set(w for w in re.findall(r'[a-z0-9]{3,}', str(s).lower()))
wc_all, wc_slow = Counter(), Counter()
for nm, s in zip(D.name, D.slow):
    ws = words(nm)
    wc_all.update(ws)
    if s:
        wc_slow.update(ws)
ns = D.slow.sum()
rows = []
for w, c in wc_slow.items():
    if c >= 5:
        rows.append((w, c, wc_all[w], c / wc_all[w] * 100))
W = pd.DataFrame(rows, columns=['word', 'n_slow', 'n_all', 'slow_pct']).sort_values('n_slow', ascending=False)
P('\n== NAME WORDS among slow growers (>=5) ==')
P(W.head(25).round(2).to_string(index=False))
P('slow names sample:', list(D[D.slow == 1].name.sample(40, random_state=1)))
D['nm_norm'] = D.name.fillna('').str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
nmc = D.groupby('nm_norm').size()
D['nm_count'] = D.nm_norm.map(nmc)
P('share whose name appears >1 time in window:', D.groupby('grp').nm_count.apply(lambda x: (x > 1).mean()).round(3).to_dict())

# ---------- model: slow vs rest at launch ----------
drop = {'ret', 'why', 'secs', 'gap', 'crash', 'hole', 'n_trades', 'late01', 'mid', 'ts', 'slot', 'trig_slot',
        'create_recv_us', 'fp_tx_at_decision'}
lfe = [c for c in L.columns if c not in drop and not c.startswith('gf_') and L[c].dtype.kind in 'fiub']
P('\n== LightGBM slow vs rest, launch inputs (%d) ==' % len(lfe))
tr = D.day <= '2026-11-22'
te = ~tr
PAR = dict(objective='binary', learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
           bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4, seed=1)


def fit(cols, mask_tr, mask_te, y='slow', tag=''):
    X = D[cols].astype(float)
    m = lgb.train(PAR, lgb.Dataset(X[mask_tr], D[y][mask_tr]), 300)
    p = m.predict(X[mask_te])
    auc = roc_auc_score(D[y][mask_te], p)
    imp = pd.Series(m.feature_importance('gain'), index=cols).sort_values(ascending=False)
    imp = (imp / imp.sum() * 100).round(1)
    yt = D[y][mask_te].values
    o = np.argsort(-p)
    top1 = yt[o[:max(1, len(o) // 100)]].mean()
    top5 = yt[o[:max(1, len(o) // 20)]].mean()
    P(f'{tag}: AUC {auc:.3f}  base {yt.mean()*100:.2f}%  top1% {top1*100:.1f}%  top5% {top5*100:.1f}%  n_test {len(yt)}')
    return m, p, imp


m0, p0, imp0 = fit(lfe, tr, te, tag='launch inputs (train 20-22, test 23-24)')
P('top gain %:', imp0.head(12).to_dict())
D.loc[te, 'p_launch'] = p0
# also slow vs fast-only and slow vs other busy
busy = D.s_buy_sol + D.dev_sol >= 0.5
fit(lfe, tr & busy, te & busy, tag='launch inputs, busy launches only')
# logistic on core 8
core = ['dev_sol', 's_buy_sol', 's_rsr_sol', 'n_buyers01', 'max_buy', 'w_known', 'cr_prev', 'k_full_n6h']
Xc = D[core].astype(float).fillna(0)
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
lr.fit(Xc[tr], D.slow[tr])
P(f'logistic core-8 AUC {roc_auc_score(D.slow[te], lr.predict_proba(Xc[te])[:,1]):.3f}; coefs',
  dict(zip(core, lr[-1].coef_[0].round(2))))

# ---------- early minutes ----------
P('\n== EARLY-MINUTE PREDICTION (train 20-22, test 23-24) ==')
for W in (60, 180, 300):
    ef = [f'{a}_{W}' for a in ('nb', 'ub', 'bsol', 'ns', 'us', 'ssol', 'rep', 'rs', 'mx')]
    D[f'sellratio_{W}'] = D[f'ssol_{W}'] / (D[f'bsol_{W}'] + 1e-9)
    ef.append(f'sellratio_{W}')
    act = D[f'mx_{W}'] < 25
    fit(ef, tr, te, tag=f'{W//60} min, early-only, all launches')
    _, _, imp = fit(lfe + ef, tr, te, tag=f'{W//60} min, launch+early, all launches')
    m, p, imp = fit(lfe + ef, tr & act, te & act, tag=f'{W//60} min, launch+early, not yet at 25 SOL')
    P('   top gain %:', imp.head(8).to_dict())
    D.loc[te & act, f'p_{W}m'] = p
    # early-only stats medians by group
    P('   medians:', D.groupby('grp')[[f'ub_{W}', f'nb_{W}', f'ns_{W}', f'rep_{W}', f'rs_{W}', f'sellratio_{W}']].median().round(2).to_dict('index'))

# causal early selection: top 1% / 2% of test coins by p_300m, entry at 5 min
P('\n== CAUSAL early pick at 5 min (test days 23-24, entry at 5-min price, gross price change, no fees) ==')
T5 = D[te & D.p_300m.notna() & D.y_now.notna()].copy()
for q in (0.01, 0.02, 0.05):
    cut = T5.p_300m.quantile(1 - q)
    s = T5[T5.p_300m >= cut]
    P(f'top {q*100:.0f}%: n={len(s)} slow share {s.slow.mean()*100:.1f}% | +30/-20/2m {s.y_now.mean()*100:+.1f}% | '
      f'+100/-20/30m {s.y_tp100_sl20_30m.mean()*100:+.1f}% | hold 30m {s.y_hold30m.mean()*100:+.1f}% (median {s.y_hold30m.median()*100:+.1f}%)')
al = T5[T5.mx_300 >= 1]
P(f'all alive-at-5min (>=1 SOL) coins n={len(al)}: +30/-20/2m {al.y_now.mean()*100:+.1f}% | +100/-20/30m {al.y_tp100_sl20_30m.mean()*100:+.1f}% | hold30m {al.y_hold30m.mean()*100:+.1f}%')

# ---------- our bot ----------
P('\n== OUR BOT (F1) ==')
sc = []
for f in glob.glob('/root/aiden-bot/research/rugmem/scores/F1_s*_2026-11-2[0-3].parquet'):
    s = pd.read_parquet(f)
    s['seed'] = int(re.search(r'_s(\d)_', f).group(1))
    sc.append(s)
S = pd.concat(sc)
S['pick'] = (S.s >= S.cut).astype(float)
S['spct'] = S.groupby(['day', 'seed']).s.rank(pct=True)
Sg = S.groupby('mint').agg(f1_pick=('pick', 'mean'), f1_pct=('spct', 'mean'))
rp = [json.loads(l) for l in open('/root/.hermes/cache/scratch/f1replay_1124.jsonl')]
r24 = pd.DataFrame([{'mint': r['mint'], 's': r['score'], 'cut': r['cut']} for r in rp if r.get('score') is not None])
r24['f1_pick'] = (r24.s >= r24.cut).astype(float)
r24['f1_pct'] = r24.s.rank(pct=True)
r24 = r24.drop_duplicates('mint').set_index('mint')[['f1_pick', 'f1_pct']]
Sg = pd.concat([Sg, r24[~r24.index.isin(Sg.index)]])
D = D.merge(Sg, left_on='mint', right_index=True, how='left')
P('F1 coverage:', D.f1_pick.notna().groupby(D.day).mean().round(3).to_dict())
P('agree check: corr(ret, x_now) =', round(D[['ret', 'x_now']].corr().iloc[0, 1], 3),
  ' sign agree', round(((D.ret > 0) == (D.x_now > 0)).mean(), 3))
gb = D.groupby('grp')
P(gb.agg(n=('mid', 'size'), f1_pick_pct=('f1_pick', lambda x: x.mean() * 100), f1_score_pctile=('f1_pct', 'median'),
         ret_mean=('ret', lambda x: x.mean() * 100), ret_med=('ret', lambda x: x.median() * 100),
         tp_hit=('why', lambda x: (x == 'take profit').mean() * 100)).round(2).to_string())
P('slow-grower share of F1 picks:', round((D.f1_pick * D.slow).sum() / D.f1_pick.sum() * 100, 2), '%; of all launches',
  round(D.slow.mean() * 100, 2), '%')
P('F1 picks among slow (expected #):', round(D[D.slow == 1].f1_pick.sum(), 1), 'of', D.slow.sum())
P('\nHOLD-LONGER (gross price change from slot-2 entry, no fees; HINDSIGHT for groups):')
cols = ['x_now', 'x_tp100_sl20_30m', 'x_tp100_30m', 'x_hold30m', 'x_hold6h']
P((D.groupby('grp')[cols].mean() * 100).round(1).to_string())
P('medians:')
P((D.groupby('grp')[cols].median() * 100).round(1).to_string())
# causal: all F1 picks (weighted by pick share)
w = D.f1_pick.fillna(0)
pk = D[w > 0]
ww = w[w > 0]
P('\nCAUSAL: F1 picks (weighted by seed pick share), n_eff=%.0f:' % ww.sum())
for c in cols + ['ret']:
    P(f'  {c}: {np.average(pk[c].fillna(0), weights=ww)*100:+.2f}%')
P('  by day x_now vs x_tp100_sl20_30m vs hold30m:')
for d, q in pk.assign(w=ww).groupby('day'):
    P('  ', d, f'n={q.w.sum():.0f}', *[f'{c}={np.average(q[c].fillna(0), weights=q.w)*100:+.1f}%' for c in ('x_now', 'x_tp100_sl20_30m', 'x_hold30m')])

# live trades
lt = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    r = json.loads(l)
    if r.get('dry') is False:
        lt[r['id']] = r
LT = pd.DataFrame([{'mint': r['mint'], 'lret': r.get('ret'), 'lnet': r.get('net_sol'), 'state': r.get('state'),
                    'fill': (r.get('fill') or {}).get('price') is not None} for r in lt.values()])
LT = LT.merge(D[['mint', 'grp', 'name', 'day']], on='mint')
P('\nLIVE trades in window by group (filled only):')
LF = LT[LT.fill]
P(LF.groupby('grp').agg(n=('mint', 'size'), ret=('lret', 'mean'), net=('lnet', 'sum')).round(4).to_string())
P('live slow growers:', LF[LF.grp == 'slow'][['name', 'day', 'lret']].to_dict('records'))

# examples
E = D[(D.slow == 1) & (D.grad == 1)].copy()
P('\n== EXAMPLES (slow, graduated) ==')
ex = E.sort_values('tgrad').iloc[np.linspace(0, len(E) - 1, 6).astype(int)]
ec = ['mint', 'name', 'day', 'hr', 't10', 't25', 't50', 'tgrad', 'js25', 'dev_sol', 's_buy_sol', 'n_buyers01', 'max_buy',
      'w_known', 'cr_prev', 'k_full_n6h', 'ub_60', 'ub_300', 'ret', 'why', 'f1_pick', 'f1_pct', 'x_hold30m', 'x_hold6h']
P(ex[ec].round(3).to_string())
D[['mint', 'name', 'day', 'grp', 't10', 't25', 't50', 'tgrad', 'js25', 'max_rs', 'dev_sol', 's_buy_sol', 'n_buyers01',
   'max_buy', 'w_known', 'w_mean', 'cr_prev', 'ret', 'f1_pick', 'x_now', 'x_hold30m', 'x_hold6h']].to_csv(f'{O}/launch_groups.csv', index=False)
# chart data
GRID = [c for c in D.columns if re.fullmatch(r'p_\d+', c)]
cd = D.groupby('grp')[GRID].median().T
cq = D.groupby('grp')[GRID].quantile(0.75).T.add_suffix('_q75')
cl = D.groupby('grp')[GRID].quantile(0.25).T.add_suffix('_q25')
pd.concat([cd, cq, cl], axis=1).assign(sec=[int(c[2:]) for c in GRID]).to_csv(f'{O}/paths.csv', index=False)
D.groupby('grp').size().to_csv(f'{O}/grp_n.csv')
open(f'{O}/summary.txt', 'w').write('\n'.join(out))
