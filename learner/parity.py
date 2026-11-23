"""Parity: aiden-paper replay of a day vs the Python research (dataset_fwd + template_features_fwd [+ shape_features_fwd],
facts outcome, LightGBM predict with the same exported models). Works with 2-model (base, template) and 3-model (+ shape)
exports.

    python learner/parity.py --models parity/models-1116-shape --bot parity/out-1117-shape --day 2026-11-17 --json X.json"""
import argparse, collections, json
import numpy as np, pandas as pd, lightgbm as lgb

S = '/root/.hermes/cache/scratch/clf'
FD = '/root/skadoosh-pump/data/facts'
ap = argparse.ArgumentParser()
ap.add_argument('--models', default='parity/models-1116')
ap.add_argument('--bot', default='parity/out-1117')
ap.add_argument('--day', default='2026-11-17')
ap.add_argument('--json', default=None)
a = ap.parse_args()

meta = json.load(open(f'{a.models}/meta.json'))
NAMES = [n for n in ('base', 'template', 'shape') if n in meta['models']]
FS = {n: meta['models'][n]['features'] for n in NAMES}
FALL = FS[NAMES[-1]]
SHP = [c for c in FALL if c not in FS['template']]
P = pd.read_parquet(f'{S}/dataset_fwd.parquet')
P = P[P.day == a.day].merge(pd.read_parquet(f'{S}/template_features_fwd.parquet'), on='mint', how='left')
if SHP:
    P = P.merge(pd.read_parquet(f'{S}/shape_features_fwd.parquet'), on='mint', how='left')
rows = [json.loads(l) for l in open(f'{a.bot}/decisions.jsonl')]
B = pd.DataFrame([{**r['f'], 'mint': r['mint'], 'ts_b': r['ts'], 'proc_us': r['proc_us'],
                   **{f's_{n}_b': r['score'].get(n) for n in NAMES}, **{f'buy_{n}_b': r['buy'].get(n) for n in NAMES}}
                  for r in rows])
O = pd.read_json(f'{a.bot}/outcomes.jsonl', lines=True).rename(columns={'ret': 'ret_b', 'gap': 'gap_b'})
B = B.merge(O[['mint', 'ret_b', 'gap_b', 'late01']], on='mint', how='left')
B_day = B[pd.to_datetime(B.ts_b, unit='s').dt.strftime('%Y-%m-%d') == a.day]
M = P.merge(B, on='mint', how='left', suffixes=('', '_bot'), indicator=True)
cov = (M._merge == 'both').mean()
extra = len(set(B_day.mint) - set(P.mint))
out = {'python_launches': len(P), 'bot_decisions_day': len(B_day), 'coverage': cov, 'bot_only': extra}
print(f'Python launches {len(P)} | bot decisions that day {len(B_day)} | coverage {cov*100:.2f}% | bot-only {extra} '
      f'(of which gap in bot {int(B_day[~B_day.mint.isin(P.mint)].gap_b.fillna(False).sum())})')
M = M[M._merge == 'both'].copy()


def same(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    both_nan = np.isnan(x) & np.isnan(y)
    tol = 1e-6 * np.maximum(np.abs(x), np.abs(y))
    return both_nan | (np.abs(x - y) <= np.maximum(tol, 1e-12))


feat_rates = {}
print('\nper-feature match (|diff| <= 1e-6 relative, or both NaN):')
for c in FALL:
    ok = same(M[c], M[c + '_bot'])
    feat_rates[c] = float(ok.mean())
    print(f'  {c:20s} {ok.mean()*100:7.2f}%  ({(~ok).sum()} differ)')
allf = np.all([same(M[c], M[c + '_bot']) for c in FALL], axis=0)
print(f'  ALL {len(FALL)} features equal on {allf.mean()*100:.2f}% of launches')
out['features'] = feat_rates
out['all_features_equal'] = float(allf.mean())
okr = same(M.ret, M.ret_b)
print(f'\noutcome return match: {okr.mean()*100:.2f}% ({(~okr).sum()} differ; bot flagged gap on {int(M.gap_b.fillna(False).sum())})')
out['outcome_match'] = float(okr.mean())
# scores
Bf = M[[c + '_bot' for c in FALL]].astype(float).copy(); Bf.columns = FALL
out['evaluator_max_diff'] = {}
print('')
for n in NAMES:
    m = lgb.Booster(model_file=f"{a.models}/{meta['models'][n]['file']}")
    M[f's_{n}_py'] = m.predict(M[FS[n]].astype(float))
    ev = float(np.abs(m.predict(Bf[FS[n]]) - M[f's_{n}_b'].astype(float)).max())
    out['evaluator_max_diff'][n] = ev
    d = np.abs(M[f's_{n}_py'] - M[f's_{n}_b'].astype(float))
    r = np.corrcoef(M[f's_{n}_py'], M[f's_{n}_b'].astype(float))[0, 1]
    print(f"score {n:8s}: Rust evaluator vs LightGBM on the bot's own features max |diff| {ev:.2e}; vs Python features: "
          f"corr {r:.6f}, equal (1e-9) on {(d < 1e-9).mean()*100:.2f}%, max |diff| {d.max():.4g}")
    out[f'score_{n}'] = {'corr': float(r), 'equal': float((d < 1e-9).mean()), 'max_diff': float(d.max())}
# picks: top 2% (cutoff, = the bot's buy flag) and top 1% (cutoff_q99, the viewer's filter)
print(f"\npicks on {a.day} (cutoffs from {meta['cutoff_day']}'s scores):")
out['picks'] = {}
for n in NAMES:
    for rule, ck in (('top2%', 'cutoff'), ('top1%', 'cutoff_q99')):
        cut = meta['models'][n].get(ck)
        if cut is None:
            continue
        pyp = M[M[f's_{n}_py'] >= cut]
        bp = B_day[B_day[f'buy_{n}_b'] == True] if ck == 'cutoff' else B_day[B_day[f's_{n}_b'].astype(float) >= cut]
        both = set(pyp.mint) & set(bp.mint)
        print(f'  {n:8s} {rule}: python {len(pyp)} buys {pyp.ret.mean()*100:+.2f}%/buy {pyp.ret.sum()*.1:+.3f} SOL | '
              f'bot {len(bp)} buys {bp.ret_b.mean()*100:+.2f}%/buy {bp.ret_b.sum()*.1:+.3f} SOL | same mints {len(both)}')
        out['picks'][f'{n} {rule}'] = {'cut': cut, 'py_n': len(pyp), 'py_pct': float(pyp.ret.mean() * 100),
                                        'py_sol': float(pyp.ret.sum() * .1), 'bot_n': len(bp),
                                        'bot_pct': float(bp.ret_b.mean() * 100), 'bot_sol': float(bp.ret_b.sum() * .1),
                                        'common': len(both)}
bad = ~allf
print(f'\nlaunches with any feature diff: {bad.sum()}; of them with late slot-0/1 trades in the bot: '
      f'{int((M.late01[bad] > 0).sum())}')
for c in FALL:
    ok = same(M[c], M[c + '_bot'])
    if (~ok).sum():
        ex = M.loc[~ok, ['mint', 'ts', c, c + '_bot', 'late01']].head(3)
        print(f'  {c}: e.g. ' + '; '.join(f"{r.mint[:8]} ts {r.ts} py {r[c]} bot {r[c + '_bot']} late {r.late01}" for _, r in ex.iterrows()))
M.to_parquet(f'{a.bot}/parity_merged.parquet')

# ---- residuals: same-second ties (python's order of launches with the same timestamp is its sort's, the bot's is
# arrival order) and, for rw_ret/rw_crash, ties between early buyers at the max 6 h count (python takes the first in the
# facts file's row order, i.e. skadoosh's wallet dictionary order; the bot the first in execution order)
F = pd.read_parquet(f'{FD}/launches-{a.day}.parquet', columns=['mint', 'ts', 'creator', 'name', 'gap'])
F['nm'] = F.name.fillna('').str.lower(); F['nms'] = F.nm.str.strip()
M = M.merge(F[['mint', 'creator', 'nm', 'nms']], on='mint', how='left')
M['k1'] = np.round(M.dev_sol.fillna(0) / 0.05).astype(int); M['k2'] = np.round(np.log(M.s_buy_sol.fillna(0) + 0.1) / 0.15).astype(int)
lsb = np.log(M.s_buy_sol.fillna(0) + 0.1); nb = M.n_buyers01.fillna(0).astype(int)
M['s1'] = np.round(lsb / 0.15).astype(int); M['s2'] = np.minimum(nb, 15)
M['c1'] = np.round(lsb / 0.30).astype(int); M['c2'] = np.minimum(nb, 15) // 3


def has_tie(df, cols, pool):
    g = pool.groupby(['ts'] + cols).size().rename('n').reset_index()
    return df.merge(g, on=['ts'] + cols, how='left').n.fillna(0).to_numpy() > 1


tie = {'cr_prev': has_tie(M, ['creator'], F), 'cr_gap_min': has_tie(M, ['creator'], F), 'nm_prev': has_tie(M, ['nm'], F),
       'tpl_n_1h': has_tie(M, ['k1', 'k2'], M), 'tpl_n_6h': has_tie(M, ['k1', 'k2'], M),
       'name_others_1h': has_tie(M, ['nms'], M)}
res = {}
if SHP:
    tie.update({'shp_n_1h': has_tie(M, ['s1', 's2'], M), 'shp_n_6h': has_tie(M, ['s1', 's2'], M),
                'csh_n_1h': has_tie(M, ['c1', 'c2'], M)})
    # python replay (clf_shape.py's loop) from 1 day before: per launch, all values rw_ret / rw_crash could take
    # under any order of the tied best wallets, and whether a same-second launch shares an early buyer
    D = pd.read_parquet(f'{S}/dataset_fwd.parquet', columns=['mint', 'ts', 'day', 'ret'])
    prev = (pd.Timestamp(a.day) - pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    D = D[(D.day >= prev) & (D.day <= a.day)].sort_values('ts', kind='stable').reset_index(drop=True)
    Bu = pd.concat([pd.read_parquet(f'{FD}/buys-{d}.parquet', columns=['mint', 'user', 'first_slot']) for d in (prev, a.day)])
    Bu = Bu[Bu.first_slot <= 1]
    buyers = Bu.groupby('mint').user.apply(list).to_dict()
    ts_, ret_, mints = D.ts.to_numpy().astype(np.int64), D.ret.clip(-1, 1).to_numpy(), D.mint.to_numpy()
    wseen = collections.defaultdict(collections.deque); wres = collections.defaultdict(collections.deque)
    pend = collections.deque(); alt = {}
    for i in range(len(D)):
        t = ts_[i]
        while pend and pend[0][0] <= t:
            rt, ws, r = pend.popleft()
            for w in ws:
                wres[w].append((rt, r, r < -0.4))
        ws = buyers.get(mints[i], [])
        cnt = {}
        for w in ws:
            q = wseen[w]
            while q and q[0] <= t - 21600: q.popleft()
            cnt[w] = len(q)
        best6 = max(cnt.values(), default=0)
        vals = set()
        if best6 > 0:
            for w in [w for w in ws if cnt[w] == best6]:
                qr = wres[w]
                while qr and qr[0][0] <= t - 21600: qr.popleft()
                vals.add((np.mean([x[1] for x in qr]), np.mean([x[2] for x in qr])) if len(qr) >= 3 else (np.nan, np.nan))
        alt[mints[i]] = (sum(1 for w in ws if best6 > 0 and cnt[w] == best6), vals)
        for w in ws:
            wseen[w].append(t)
        if not np.isnan(ret_[i]):
            pend.append((t + 150, ws, ret_[i]))
    # same-second launches sharing an early buyer
    ts_of = dict(zip(D.mint, D.ts))
    by_ts_w = collections.Counter((ts_of[m], w) for m, ws in buyers.items() if m in ts_of for w in ws)
    wtie = np.array([any(by_ts_w[(t, w)] > 1 for w in buyers.get(m, [])) for m, t in zip(M.mint, M.ts)])
    for c in ('rw_max_1h', 'rw_max_6h', 'rw_n3_1h'):
        tie[c] = wtie
    for c, j in (('rw_ret_6h', 0), ('rw_crash_6h', 1)):
        ok_alt = np.array([any(same([v[j]], [b])[0] for v in alt.get(m, (0, set()))[1])
                           for m, b in zip(M.mint, M[c + '_bot'])])
        tie[c] = wtie | ok_alt
    nb_tied = np.array([alt.get(m, (0, set()))[0] for m in M.mint])
    print(f'\nrw_ret_6h: {int((nb_tied > 1).sum())} launches have 2+ early buyers tied at the max 6 h count (order decides)')
print('\ndifferences explained by a same-second tie (same creator / name / template / shape key, or a shared early buyer '
      'at the same ts) or, for rw_ret/rw_crash, by the order of tied best wallets (bot value = one of the tied values):')
for c, t in tie.items():
    bad = ~same(M[c], M[c + '_bot'])
    res[c] = {'differ': int(bad.sum()), 'explained': int((bad & t).sum()),
              'match_when_unexplained': float(same(M[c], M[c + '_bot'])[~t].mean())}
    print(f'  {c:15s} differ {bad.sum():5d}, of which explained {(bad & t).sum():5d}; match rate on the other launches '
          f'{res[c]["match_when_unexplained"]*100:.2f}% ({(~t).sum()} launches)')
if a.json:
    out['ties'] = res
    json.dump(out, open(a.json, 'w'), indent=1)
