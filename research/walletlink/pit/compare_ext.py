"""Live whale bot (real trades) vs wallet-link rule c2, on the extended point-in-time data (run after pit_bt_ext.py).
Real: data-live-whale/trades.jsonl, last row per id, dry/probe skipped, net = chain_net_sol else net_sol.
c2 on real trades: keep a real trade if its launch passes c2 (live-rule copy whose creator or slot 0-1 buyer is in the
triggering whale's own cluster, point-in-time), before the max-5-open cap.
Backtest P&L/buy = size*(ret+0.006)-0.0006 on stored slot-2 results. out: compare_ext.txt, ext/compare.json (for the chart)"""
import json
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/walletlink/pit'; OUT = '/root/aiden-bot/research/walletlink/pit'
P = pd.read_parquet(f'{S}/ext/linked_pit_ext.parquet').set_index('mint')
C = json.load(open(f'{S}/ext/curves_ext.json'))
out = []
def p(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)
def drop(v):
    c = np.cumsum(np.asarray(v, float)); return float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c)) if len(c) else 0.0
R = {}
for l in open('/root/aiden-bot/data-live-whale/trades.jsonl'):
    r = json.loads(l); R[r['id']] = r
L = pd.DataFrame(R.values())
L = L[(L.dry == False) & (L.probe != True)].sort_values('opened_at').reset_index(drop=True)
L['net'] = L.chain_net_sol.where(L.chain_net_sol.notna(), L.net_sol)
L['day'] = pd.to_datetime(L.opened_at, unit='s').dt.strftime('%d %b')
p('states', L.state.value_counts().to_dict(), ' failed rows net', round(float(L[L.state == 'failed'].net.sum()), 4))
L = L[L.state.isin(['closed', 'failed'])]
t0, t1 = float(L.opened_at.min()), float(L.opened_at.max())
p(f'window {pd.to_datetime(t0, unit="s")} .. {pd.to_datetime(t1, unit="s")} UTC; launch table ends {pd.to_datetime(P.ts.max(), unit="s")}')
L['in_tab'] = L.mint.isin(P.index)
L['c2'] = L.mint.map(P.selC2).fillna(False).astype(bool)
L['a_rule'] = L.mint.map(P.selA).fillna(False).astype(bool)
L['linked'] = L.mint.map(P.linked).fillna(False).astype(bool)
p(f'real trades {len(L)}; in launch table {int(L.in_tab.sum())}; picked by the rebuilt live rule {int(L.a_rule.sum())}; pass c2 {int(L.c2.sum())}')
def row(lab, x):
    return f'{lab:34s} {len(x):5d} {int((x.net > 0).sum()):5d} {100*(x.net > 0).mean() if len(x) else 0:5.0f}% {x.net.sum():+8.3f} {drop(x.net.values):7.3f}'
p('\n(a)/(b) REAL trades, 0.03 SOL each')
p(f'{"":34s} {"buys":>5s} {"wins":>5s} {"win%":>6s} {"net SOL":>8s} {"drop":>7s}')
p(row('live bot, all real trades', L))
p(row('c2 keeps (real fills)', L[L.c2]))
p(row('c2 skips (real fills)', L[~L.c2]))
p('per day (real net SOL):')
p(f'{"day":8s} {"live buys":>9s} {"live net":>9s} {"c2 buys":>8s} {"c2 net":>8s} {"skipped net":>11s}')
for d, g in L.groupby('day', sort=False):
    k = g[g.c2]; p(f'{d:8s} {len(g):9d} {g.net.sum():+9.3f} {len(k):8d} {k.net.sum():+8.3f} {g[~g.c2].net.sum():+11.3f}')
# c2 backtest buys in the live window that live did not make
cv = C['c2 linked to the trigger whale cluster only']; t = np.array(cv['t']); pn = np.diff(np.r_[0, cv['c']]); mm = np.array(cv['mints'])
w = (t >= t0 - 2) & (t <= t1)
miss = w & ~np.isin(mm, L.mint.values)
p(f'\nc2 backtest buys in the live window: {int(w.sum())}, P&L {pn[w].sum():+.3f}; of them NOT bought live: {int(miss.sum())}, stored P&L {pn[miss].sum():+.3f}'
  f' (wins {int((P.loc[mm[miss], "ret"] > 0).sum())})')
p(f'  c2 on real trades + c2 buys live missed (stored): {L[L.c2].net.sum() + pn[miss].sum():+.3f} SOL, {int(L.c2.sum()) + int(miss.sum())} buys')
ca = C['a live rule']; ta = np.array(ca['t']); pa = np.diff(np.r_[0, ca['c']]); wa = (ta >= t0 - 2) & (ta <= t1)
p(f'backtest live rule same window: {int(wa.sum())} buys, stored P&L {pa[wa].sum():+.3f}, drop {drop(pa[wa]):.3f};  c2: drop {drop(pn[w]):.3f}')
j = L[L.in_tab].join(P[['ret']].rename(columns={'ret': 'ret_stored'}), on='mint')
p(f'same coins real vs stored ret: n {len(j)} mean real {j.ret.mean():+.3f} stored {j.ret_stored.mean():+.3f}')
# (c) backtest per period / day
p('\n(c) BACKTEST (stored results, max 5 open)')
V = [('a live rule', 'live rule @0.03'), ('c2 linked to the trigger whale cluster only', 'c2 @0.03'), ('f = c2 at 0.06 SOL', 'c2 @0.06')]
OOS = pd.Timestamp('2026-12-05').timestamp()
p(f'{"":16s} | {"30 Nov-4 Dec (in-sample)":^27s} | {"5 Dec-now (unseen)":^27s} | {"all":^20s}')
p(f'{"":16s} | {"buys":>5s} {"P&L":>7s} {"drop":>6s} {"win%":>5s} | {"buys":>5s} {"P&L":>7s} {"drop":>6s} {"win%":>5s} | {"P&L":>7s} {"drop":>6s}')
days = {}
for k, lab in V:
    cv = C[k]; t = np.array(cv['t']); pv = np.diff(np.r_[0, cv['c']]); rt = P.loc[cv['mints'], 'ret'].values
    s = []
    for m in (t < OOS, t >= OOS):
        s.append(f'{int(m.sum()):5d} {pv[m].sum():+7.3f} {drop(pv[m]):6.3f} {100*(rt[m] > 0).mean():5.1f}')
    p(f'{lab:16s} | {s[0]} | {s[1]} | {pv.sum():+7.3f} {drop(pv):6.3f}')
    dd = pd.to_datetime(t, unit='s').strftime('%d %b')
    days[lab] = pd.DataFrame(dict(d=dd, p=pv)).groupby('d', sort=False).p.agg(['size', 'sum'])
p('per day: buys / P&L SOL')
p(f'{"day":7s} ' + ' '.join(f'{lab:>17s}' for _, lab in V))
for d in days['live rule @0.03'].index:
    p(f'{d:7s} ' + ' '.join(f'{int(days[lab].loc[d, "size"]) if d in days[lab].index else 0:5d} {days[lab].loc[d, "sum"] if d in days[lab].index else 0:+11.3f}' for _, lab in V))
# (d) worst live groups (by name)
p('\n(d) worst real-trade groups (same name), what c2 would have done')
p(f'{"name":28s} {"buys":>4s} {"net":>7s} {"wins":>4s} | {"c2 kept":>7s} {"kept net":>8s} | {"skipped":>7s} {"skipped net":>11s}')
G = L.groupby('name').agg(n=('net', 'size'), net=('net', 'sum'), wins=('net', lambda x: int((x > 0).sum()))).sort_values('net')
for nm, g in G.head(10).iterrows():
    x = L[L.name == nm]; k = x[x.c2]
    p(f'{str(nm)[:28]:28s} {int(g.n):4d} {g.net:+7.3f} {int(g.wins):4d} | {len(k):7d} {k.net.sum():+8.3f} | {len(x) - len(k):7d} {x[~x.c2].net.sum():+11.3f}')
sat = L[L.name.str.contains('Satoshi Fake News', na=False)]
p(f'Satoshi Fake News real: {len(sat)} buys, net {sat.net.sum():+.3f}, lost {(sat.net < 0).sum()}; c2 keeps {int(sat.c2.sum())}; linked to any cluster {int(sat.linked.sum())}')
open(f'{OUT}/compare_ext.txt', 'w').write('\n'.join(out) + '\n')
json.dump(dict(t0=t0, live_t=L.opened_at.tolist(), live_net=L.net.tolist(), live_c2=L.c2.tolist()), open(f'{S}/ext/compare.json', 'w'))
