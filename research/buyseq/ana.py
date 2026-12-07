"""Stage-2 extras: (1) late buys vs slot-2 buys per variant, (2) same-coin waiting cost (coin bought by BASE at slot 2 AND by
BUYSEQ later: entry price + ret difference), (3) feature importance top 15 (gain share, mean over days, seed(s) in TAG).
usage: ana.py TAG  -> ana_<TAG>.txt"""
import sys, glob, numpy as np, pandas as pd
R = '/root/aiden-bot/research/buyseq'; TAG = sys.argv[1]
L = pd.read_parquet(f'{R}/legs_{TAG}.parquet'); L['late'] = L.k > 1
out = []
pd.set_option('display.width', 250)
T = L[L['var'] != 'BASE'].groupby(['var', 'late']).agg(buys=('ret', 'size'), mean_ret=('ret', 'mean'), rug=('rug', 'mean'), tp=('tp', 'mean'),
                                                    entry_vs_slot2=('pr2', 'mean'), med_slot=('k', lambda x: (x + 1).median()), sol=('sol', 'sum'))
T['buys'] = T.buys / L.seed.nunique(); T['sol'] = T.sol / L.seed.nunique()
out += ['(1) BUYSEQ buys at slot 2 (late=False) vs later slots (late=True), all periods, per seed average', T.round(4).to_string()]
rows = []
for (v, s), g in L[L['var'] != 'BASE'].groupby(['var', 'seed']):
    B = L[(L['var'] == 'BASE') & (L.seed == s)].set_index('mint')
    x = g[g.late & g.mint.isin(B.index)]
    if not len(x): continue
    rows.append(dict(var=v, seed=s, coins=len(x), entry_vs_slot2=x.pr2.mean(), ret_late=x.ret.mean(), ret_slot2=B.loc[x.mint].ret.mean(),
                     rug_late=x.rug.mean(), rug_slot2=B.loc[x.mint].rug.mean()))
if rows:
    W = pd.DataFrame(rows).groupby('var').mean(numeric_only=True).drop(columns='seed')
    out += ['', '(2) SAME coins: bought by BASE at slot 2 AND by BUYSEQ later (BUYSEQ waited for more slots): entry price and result', W.round(4).to_string()]
    nb = L[(L['var'] != 'BASE') & L.late]
    allb = set(zip(L[L['var'] == 'BASE'].seed, L[L['var'] == 'BASE'].mint))
    nb = nb[[(s, m) not in allb for s, m in zip(nb.seed, nb.mint)]]
    out += ['', 'late buys of coins BASE did NOT buy: ' + nb.groupby('var').agg(n=('ret', 'size'), mean_ret=('ret', 'mean'), rug=('rug', 'mean'),
            entry_vs_slot2=('pr2', 'mean')).assign(n=lambda d: d.n / L.seed.nunique()).round(4).to_string()]
import re
models = sorted({re.match(r'^(BS|NSCS|NSAC|NSC|NS)', v).group(1) for v in L['var'].unique() if re.match(r'^(BS|NS)', v)})
for mdl in models:
    I = []
    for s in sorted(L[L['var'].str.match(mdl + r'\d')].seed.unique()):
        for f in glob.glob(f'{R}/cache/imp/{mdl}_s{s}_*.csv'):
            d = pd.read_csv(f); d['share'] = d.gain / d.gain.sum(); I.append(d)
    if not I: continue
    I = pd.concat(I).groupby('f').share.mean().sort_values(ascending=False)
    out += ['', f'(3) {mdl} feature importance (gain share %, mean over nightly models) top 15', (100 * I.head(15)).round(1).to_string()]
open(f'{R}/ana_{TAG}.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
