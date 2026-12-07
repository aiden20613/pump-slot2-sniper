"""Extra checks for the point-in-time study: what links launches (whale itself in slot 0-1 vs co-signer), the live whale
bot's real trades vs the backtest on the same window, and a stream-only index (pump-feed relay data, no RPC).
run after pit_bt.py: skadoosh python extra.py"""
import json, glob, collections
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/walletlink/pit'; OUT = '/root/aiden-bot/research/walletlink/pit'
P = pd.read_parquet(f'{S}/linked_pit.parquet').sort_values(['ts'], kind='stable').reset_index(drop=True)
T = pd.read_parquet(f'{S}/launch_pit.parquet').set_index('mint')
curves = json.load(open(f'{S}/curves.json'))
out = []
def p(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)
# 1) what links
P['kind'] = P.lk_via.str.extract(r'<(\w+)>')[0]
p('== linking edge kind of linked launches (IS / OOS) ==')
p(P[P.linked].groupby([P.day >= '2026-12-05', 'kind']).size().to_string())
for lab in ('b linked copies only', 'c2 linked to the trigger whale cluster only'):
    m = set(curves[lab]['mints']); x = P[P.mint.isin(m)]
    p(f'{lab}: buys by link kind', x.kind.value_counts().to_dict(),
      ' P&L by kind', {k: round(float((0.03 * (g.ret + 0.006) - 0.0006).sum()), 3) for k, g in x.groupby('kind')})
# 2) live whale bot real trades vs backtest
R = {}
for l in open('/root/aiden-bot/data-live-whale/trades.jsonl'):
    r = json.loads(l); R[r['id']] = r
L = pd.DataFrame(R.values()); L = L[(L.dry == False) & (L.state == 'closed')].sort_values('opened_at')
t0, t1 = L.opened_at.min(), L.opened_at.max()
c = L.net_sol.cumsum().values; dd = float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c))
L['day'] = pd.to_datetime(L.opened_at, unit='s').dt.strftime('%m-%d')
p(f'== live whale bot, real trades {pd.to_datetime(t0, unit="s")} .. {pd.to_datetime(t1, unit="s")} UTC ==')
p(f'buys {len(L)}  net {L.net_sol.sum():+.3f} SOL  worst drop {dd:.3f}  win {100*(L.ret>0).mean():.0f}%  by day', L.groupby('day').net_sol.sum().round(3).to_dict())
sat = L[L.name.str.contains('Satoshi Fake News', na=False)]
p(f'live Satoshi Fake News buys {len(sat)}  net {sat.net_sol.sum():+.3f}  lost {(sat.net_sol < 0).sum()}/{len(sat)}')
lm = set(L.mint)
for lab in ('a live rule', 'b linked copies only', 'c skip copies linked to another cluster', 'c2 linked to the trigger whale cluster only', 'd cluster trigger (no dev match)'):
    cv = curves[lab]; t = np.array(cv['t']); cc = np.r_[0, np.array(cv['c'])]; pn = np.diff(cc)
    m = (t >= int(t0) - 2) & (t <= int(t1))
    q = pn[m]; cq = np.cumsum(q); d2 = float(np.max(np.maximum.accumulate(np.r_[0, cq])[1:] - cq)) if len(q) else 0
    mints = np.array(cv['mints'])[m]
    lr = L[L.mint.isin(set(mints))]
    p(f'backtest {lab:45s} same window: buys {m.sum():4d}  P&L {q.sum():+.3f}  drop {d2:.3f}  | live buys also picked {len(lr)}/{len(L)} (their real net {lr.net_sol.sum():+.3f})')
# paper-vs-real gap on the same coins (stored ret vs real ret)
j = L.merge(P[['mint', 'ret']], on='mint', suffixes=('_live', '_stored'))
p(f'same coins live vs stored ret: n {len(j)}  mean live ret {j.ret_live.mean():+.3f}  mean stored {j.ret_stored.mean():+.3f}  (live net/buy {L.net_sol.mean():+.4f})')
# 3) stream-only index: co-users of pump txs (multi-user TradeEvent txs) and create-tx co-signers, no RPC
MU = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/x/MU_*.parquet')], ignore_index=True).drop_duplicates('sig')
CT = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/x/CT_*.parquet')], ignore_index=True).drop_duplicates('sig')
TT = pd.read_parquet(f'{S}/launch_pit.parquet')
sl = np.sort(TT.slot.values); tsx = TT.ts.values[np.argsort(TT.slot.values)]
def s2t(s): return np.interp(s, sl, tsx)
MU['t'] = s2t(MU.slot.values); CT['t'] = s2t(CT.slot.values)
p(f'== stream-only index: multi-user pump txs {len(MU)}, create txs {len(CT)} ({CT.signers.str.count(",").gt(0).mean()*100:.0f}% with >1 signer) ==')
groups = [(t, u.split(',')) for t, u in zip(MU.t.values, MU.users.values)] + \
         [(t, list(dict.fromkeys([f] + s.split(',')))) for t, f, s in zip(CT.t.values, CT.fp.values, CT.signers.values)]
# drop the mint keypair (create signer that is the mint) from create groups
mints = set(TT.mint)
groups = [(t, [u for u in g if u not in mints]) for t, g in groups]
groups = [(t, g) for t, g in groups if len(g) >= 2]
groups.sort(key=lambda x: x[0])
known = TT[TT.whale].groupby('w_user').w_ets.min().to_dict()
# 1 hop: wallets co-appearing with a known whale; 2 hops: wallets co-appearing with a 1-hop wallet (both from the stream)
S0 = pd.read_parquet(f'{S}/s0.parquet'); S0 = S0[S0.isb == 1]
parts = collections.defaultdict(set)
for m, u in zip(S0.mid.values, S0.user.values): parts[m].add(u)
for m, c in zip(TT.mid.values, TT.creator.values): parts[m].add(c)
P2 = TT.sort_values('ts', kind='stable')
gi = 0; hop1 = {}; hop2 = {}; byw = collections.defaultdict(set)
res1 = {}; res2 = {}
pending = []  # groups seen before a whale became known are kept: a live bot keeps the whole co-signer graph
adj = collections.defaultdict(set)
kl = sorted((t, w) for w, t in known.items()); ki = 0; wset = set()
for mid, t in zip(P2.mid.values, P2.ts.values):
    while gi < len(groups) and groups[gi][0] < t:
        tg, g = groups[gi]; gi += 1
        for u in g: adj[u].update(x for x in g if x != u)
    while ki < len(kl) and kl[ki][0] < t: wset.add(kl[ki][1]); ki += 1
    pr = parts[mid]
    l1 = any(u in wset for u in pr) or any(not wset.isdisjoint(adj.get(u, ())) for u in pr)
    res1[mid] = l1
    if not l1:
        l2 = any(any(not wset.isdisjoint(adj.get(x, ())) for x in adj.get(u, ())) for u in pr if len(adj.get(u, ())) < 500)
    else: l2 = True
    res2[mid] = l2
TT['ls1'] = TT.mid.map(res1); TT['ls2'] = TT.mid.map(res2)
TT = TT.merge(P[['mint', 'linked']], on='mint')
for per, m in (('IS', TT.day < '2026-12-05'), ('OOS', TT.day >= '2026-12-05')):
    x = TT[m]
    for col in ('linked', 'ls1', 'ls2'):
        p(f'{per} {col:7s} linked {int(x[col].sum()):5d} ({100*x[col].mean():.2f}%)  whale% linked {100*x[x[col]].whale.mean():.2f}  not {100*x[~x[col]].whale.mean():.3f}'
          f'  whale coins linked {100*x[x.whale][col].mean():.1f}%  overlap with RPC-linked {int((x[col] & x.linked).sum())}')
TT[['mint', 'ls1', 'ls2']].to_parquet(f'{S}/stream_linked.parquet')
p('index size: wallets in co-signer graph', len(adj), ' edges', sum(len(v) for v in adj.values()) // 2)
open(f'{OUT}/extra.txt', 'w').write('\n'.join(out) + '\n')
