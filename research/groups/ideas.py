import json, pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/groups'
X = pd.read_parquet(f'{S}/why.parquet').sort_values('t0'); W = pd.read_parquet(f'{S}/coin_wallets.parquet'); hub = set(pd.read_parquet(f'{S}/hubs.parquet').w)
T = pd.DataFrame([json.loads(l) for l in open(f'{S}/trace.jsonl')])
CR = pd.read_parquet(f'{S}/all_cr.parquet', columns=['mint', 'creator', 'ts']); E = pd.read_parquet(f'{S}/all_e01.parquet', columns=['user', 'ts'])
X['t_exit'] = X.t0 + X.secs.fillna(120)
vis = {m: set(g.wallet) - hub for m, g in W[W.role.isin(['creator', 'early'])].groupby('mint')}
sel = {m: set(g.wallet) - hub for m, g in W[W.role.str.startswith('seller')].groupby('mint')}
opsel = {m: set(g.wallet) - hub for m, g in W[W.role.isin(['seller:early01', 'seller:creator', 'seller:never_bought'])].groupby('mint')}
rugs = X[X.cls == 'rug']
def evaluate(lab, listfn, k=1):
    caught = []
    for c in X.itertuples():
        prior = rugs[rugs.t_exit < c.t0]                       # rugs whose crash we had already seen
        L = set().union(*[listfn(m) for m in prior.mint]) if len(prior) else set()
        caught.append(len(vis.get(c.mint, set()) & L) >= k)
    Y = X.assign(skip=caught)
    s = Y[Y.skip]
    print(f'{lab:44s} k={k}: rugs caught {int((s.cls=="rug").sum()):3d}/{len(rugs)}  winners blocked {int((s.cls=="win").sum()):3d}/{int((X.cls=="win").sum())}  '
          f'flat {int((s.cls=="flat").sum()):3d}  SOL saved {-s.net_sol.sum():+.3f}  (rugs {-s[s.cls=="rug"].net_sol.sum():+.3f}, winners lost {s[s.cls=="win"].net_sol.sum():.3f})')
    return Y
evaluate('I1 rug-seller list (all crash sellers)', lambda m: sel.get(m, set()))
evaluate('I1 rug-seller list (all crash sellers)', lambda m: sel.get(m, set()), 2)
evaluate('I1b operator sellers (early01/creator/xfer)', lambda m: opsel.get(m, set()))
evaluate('I2 rug-coin slot0-1 wallets+creator', lambda m: vis.get(m, set()))
evaluate('I2 rug-coin slot0-1 wallets+creator', lambda m: vis.get(m, set()), 2)
evaluate('I2 rug-coin slot0-1 wallets+creator', lambda m: vis.get(m, set()), 3)
# fw_w_rug60 thresholds (causal, from the rug model build)
for k in [3, 5, 8, 12]:
    s = X[X.fw_w_rug60 >= k]
    print(f'I4 fw_w_rug60>={k:2d}: rugs {int((s.cls=="rug").sum())}/{int(X[X.fw_w_rug60.notna()].cls.eq("rug").sum())} wins {int((s.cls=="win").sum())}/{int(X[X.fw_w_rug60.notna()].cls.eq("win").sum())} SOL saved {-s.net_sol.sum():+.3f}')
for k in [0.2, 0.25, 0.3]:
    s = X[X.rug_p >= k]; n = X[X.rug_p.notna()]
    print(f'rug_p>={k}: rugs {int((s.cls=="rug").sum())}/{int(n.cls.eq("rug").sum())} wins {int((s.cls=="win").sum())}/{int(n.cls.eq("win").sum())} SOL saved {-s.net_sol.sum():+.3f}')
# I3 funder list: on traced creators only (all rug creators + 30 random winners)
tc = T[T.kind == 'creator'].merge(X[['mint', 't0', 't_exit', 'cls', 'net_sol']], on='mint')
tc = tc.sort_values('t0_y' if 't0_y' in tc else 't0')
t0c = 't0_y' if 't0_y' in tc else 't0'
fl = []
for r in tc.itertuples():
    prior = tc[(tc.cls == 'rug') & (tc.t_exit < getattr(r, t0c))]
    known = set(prior.funder.dropna()) | set(prior.wallet) | set(prior.sent_to.dropna() if 'sent_to' in prior else [])
    fl.append(isinstance(r.funder, str) and r.funder in known)
tc['hit'] = fl
print('I3 funder-list (traced only): rug creators caught', int(tc[(tc.cls == 'rug')].hit.sum()), '/', int((tc.cls == 'rug').sum()), 'winners (of 30 traced)', int(tc[tc.cls == 'win'].hit.sum()))
# funding facts
cr = T[T.kind == 'creator'].merge(X[['mint', 'cls']], on='mint')
allcr = set(CR.creator); alle = set(E.user)
for g, x in cr.groupby('cls'):
    f = x[x.funder.notna()]
    print(g, 'traced', len(x), 'funder found', len(f), 'dt<=5s', int((f.fund_dt <= 5).sum()), 'dt<=60s', int((f.fund_dt <= 60).sum()), 'median dt', f.fund_dt.median(),
          'funder is a pump creator (Nov)', int(f.funder.isin(allcr).sum()), 'funder bought slot0-1 somewhere', int(f.funder.isin(alle).sum()),
          'funder hist<15 txs before', int((x.n_sigs < 15).sum()), 'distinct funders', f.funder.nunique(), 'fund_sol med', round(f.fund_sol.median(), 2))
s = T[T.kind == 'seller']
print('sellers traced', len(s), 'token source found', s.tok_from.notna().sum(), 'tok_dt median', s.tok_dt.median(), 'distinct', s.tok_from.nunique(),
      'tok_from is the coin creator', int((s.tok_from == s.mint.map(X.set_index('mint').creator)).sum()))
