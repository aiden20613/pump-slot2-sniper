"""Step 4: point-in-time 'whale cluster' signal + backtest on the whale rule (dev N1 M60, max 5 open, 0.03 SOL).
Cluster at time t = the studied whale wallets known by t (first whale buy in the launch table) + every wallet with a
STRONG edge to such a whale whose first evidence tx is before t (cosign, paid_by, >=0.05 SOL transfer, close/rent,
airdrop fee payer; hubs excluded). A launch is 'linked' when its creator or any slot 0-1 buyer is in the cluster at
the create time (visible from the create tx / slot-0 TradeEvents, i.e. before any whale buy).
P&L per buy at 0.03 SOL = 0.03*(ret+0.006)-0.0006 (stored ret, same as keystop.py). run: skadoosh python bt_link.py"""
import json, glob, collections
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/walletlink'; OUT = '/root/aiden-bot/research/walletlink'
T = pd.read_parquet('/root/.hermes/cache/scratch/whale/launch_whale.parquet')
T['dev4'] = T.dev_sol.round(4)
C = json.load(open(f'{S}/cases.json')); WH = C['whales']
hubs = set(json.load(open(f'{S}/links_strict.json'))['hubs'])
STR = {'cosign', 'paid_by', 'sol_in', 'sol_out', 'close_in', 'rent_to', 'airdrop_fp'}
known = T[T.whale & T.w_user.isin(WH)].groupby('w_user').w_ets.min().to_dict()
since = {}  # wallet -> time it joins the cluster
for w, t in known.items(): since[w] = t
link_ev = {}
for l in open(f'{S}/edges_strict.jsonl'):
    e = json.loads(l)
    if e['a'] not in known or e['kind'] not in STR or e['b'] in hubs: continue
    t = max(e['bt'], known[e['a']])
    if t < since.get(e['b'], 9e18): since[e['b']] = t; link_ev[e['b']] = (e['a'], e['kind'], e['sig'], e['bt'])
print('cluster wallets', len(since))
S0 = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/s0/*.parquet')], ignore_index=True)
S0 = S0[S0.isb == 1]
mid2 = T.set_index('mid')
lk = np.zeros(len(T), bool); lk_who = {}
ts_by_mid = dict(zip(T.mid, T.ts)); idx_by_mid = {m: i for i, m in enumerate(T.mid)}
for m, users in S0.groupby('mid').user:
    i = idx_by_mid[m]; t0 = ts_by_mid[m]
    for u in set(users):
        if since.get(u, 9e18) < t0: lk[i] = True; lk_who[i] = u; break
for i, (c, t0) in enumerate(zip(T.creator, T.ts)):
    if not lk[i] and since.get(c, 9e18) < t0: lk[i] = True; lk_who[i] = c
T['linked'] = lk
T['has_s0'] = T.mid.isin(set(S0.mid))
print('launches', len(T), 'with slot0-1 buyers decoded', int(T.has_s0.sum()), 'linked', int(lk.sum()))
# who gets pumped: whale share among linked vs not
T['wh_any'] = T.whale
T['wh_cl'] = T.whale & T.w_user.isin(WH)
tab = T.groupby('linked').agg(n=('mid', 'size'), whale=('wh_any', 'mean'), whale_studied=('wh_cl', 'mean'), ret=('ret', 'mean'))
print(tab)
T = T.sort_values('ts', kind='stable').reset_index(drop=True)
ts = T.ts.values; keys = T.dev4.values; wets = T.w_ets.values; hold = T.secs.fillna(120).values; ret = T.ret.values; L = T.linked.values
def rule_sel(N=1, M=60):
    idx = collections.defaultdict(list); sel = []
    for i in range(len(T)):
        k = keys[i]
        if isinstance(k, float) and (np.isnan(k) or k == 0): continue
        prev = [j for j in idx[k] if ts[j] >= ts[i] - M * 60]
        if len(prev) >= N and any(wets[j] == wets[j] and wets[j] <= ts[i] for j in prev): sel.append(i)
        idx[k].append(i)
    return sel
def run(sel, label):
    open_ = []; out = []
    for i in sorted(set(sel)):
        if ret[i] != ret[i]: continue
        open_ = [e for e in open_ if e > ts[i]]
        if len(open_) >= 5: continue
        open_.append(ts[i] + hold[i]); out.append(i)
    out = np.array(out, int)
    p = 0.03 * (ret[out] + 0.006) - 0.0006; c = np.cumsum(p)
    dd = float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c)) if len(c) else 0
    byd = pd.Series(p).groupby(T.day.values[out]).sum()
    return dict(rule=label, buys=len(out), pnl=round(p.sum(), 2), drop=round(dd, 2), per_buy_pct=round(100 * p.mean() / 0.03, 2) if len(p) else 0,
                win=round(100 * (ret[out] > 0).mean(), 1) if len(out) else 0, days=' '.join(f'{d[5:]} {v:+.2f}' for d, v in byd.items())), out, c
base = rule_sel()
lk_all = [i for i in range(len(T)) if L[i] and keys[i] == keys[i] and keys[i] > 0]
# 'pre-whale' group start: a linked launch whose dev amount group had a linked launch in the last 60 min (no whale needed)
idx = collections.defaultdict(list); grp_lk = []
for i in range(len(T)):
    k = keys[i]
    if isinstance(k, float) and (np.isnan(k) or k == 0): continue
    if L[i] and any(ts[j] >= ts[i] - 3600 for j in idx[k]): grp_lk.append(i)
    if L[i]: idx[k].append(i)
R = []; curves = {}
for lab, sel in (('live rule (dev N1 M60)', base), ('live rule, only linked copies', [i for i in base if L[i]]),
                 ('live rule, only NOT linked copies', [i for i in base if not L[i]]),
                 ('every linked launch (no whale wait)', lk_all), ('linked + earlier linked copy same dev amount <60 min', grp_lk),
                 ('live rule OR linked', base + lk_all)):
    r, out, c = run(sel, lab); R.append(r); curves[lab] = (ts[out], c)
R = pd.DataFrame(R); print(R.to_string(index=False))
R.to_csv(f'{OUT}/bt_link.csv', index=False)
# linked share among base buys and whale-pumped coins
b = np.array(base)
print('base candidates', len(b), 'linked share', round(L[b].mean(), 3), ' whale-pumped coins of studied whales linked at create:',
      round(T[T.wh_cl].linked.mean(), 3), 'n', int(T.wh_cl.sum()))
# whale probability by group linked status (copies after the first pump)
json.dump({k: [list(map(int, v[0])), list(map(float, v[1]))] for k, v in curves.items()}, open(f'{S}/bt_curves.json', 'w'))
T[['mid', 'mint', 'ts', 'day', 'name', 'dev4', 'creator', 'whale', 'w_user', 'ret', 'linked']].assign(
    linked_via=[lk_who.get(i, '') for i in range(len(T))]).query('linked').to_csv(f'{OUT}/linked_launches.csv', index=False)
