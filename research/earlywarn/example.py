"""Timelines for one saved rug and one false alarm on a winner. usage: example.py RULE D"""
import sys, json, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/earlywarn'
rule = sys.argv[1]; d = int(sys.argv[2])
E = pd.read_parquet(f'{S}/events.parquet').set_index('id'); R = pd.read_parquet(f'{S}/res.parquet')
T = pd.read_parquet(f'{S}/trades.parquet').set_index('id'); C = pd.read_parquet(f'{S}/curve.parquet')
TX = {}
import os
for fx in (f'{S}/txs.jsonl', f'{S}/txs2.jsonl'):
    if os.path.exists(fx):
        for l in open(fx):
            r = json.loads(l); TX[r['sig']] = r
R = R[(R.rule == rule) & (R.d == d) & R.have]
R['dl'] = R.net_w - R.net
sh = lambda w: (w[:4] + '..' + w[-3:]) if isinstance(w, str) else '-'
def timeline(tid, title):
    r = T.loc[tid]; e = E.loc[tid]; x = R[R.id == tid].iloc[0]
    g = C[C.mint == r.mint].sort_values(['slot', 'recv', 'seq'])
    t_of = g.groupby('slot').recv.min() / 1e6
    t0 = g[g.slot == r.c_slot].recv.min() / 1e6 if (g.slot == r.c_slot).any() else r.t0
    ts = lambda s: f'{(t_of.get(s, np.nan) - t0):+.2f}s' if s in t_of.index else f'~{(s - r.c_slot) * 0.215:+.1f}s(slot est)'
    print(f'== {title}: {r.mint} id {tid}, size {r['size']} SOL, real ret {r.ret:+.1%} net {r.net:+.4f}, exit {r.sale_reason}')
    print(f'  launch slot {r.c_slot} (t=0) | our buy slot {r.buy_slot} ({ts(r.buy_slot)}) entry price {r.entry:.3e}')
    xs = []
    for s in json.load(open(f'{S}/sigs/{tid}.json')):
        t = TX.get(s['sig'])
        if t and t.get('xf'):
            for f in t['xf']: xs.append((t['slot'], f['src_own'] or f['auth'], f['dst_own'], f['amt']))
    early = set(g[(g.slot - r.c_slot <= 1) & (g.isb == 1)].user)
    if xs:
        X = pd.DataFrame(xs, columns=['slot', 'a', 'b', 'amt'])
        pre = X[X.slot < r.buy_slot]
        print(f'  transfers before our buy: {len(pre)} to {pre.b.nunique()} wallets, total {pre.amt.sum() / 1e13:.1f}% of supply, largest {pre.amt.max() / 1e13 if len(pre) else 0:.2f}%, senders {pre.a.nunique()}')
    for s_, a, b, amt in sorted(xs, key=lambda z: -z[3])[:3]:
        role = 'creator' if a == r.creator else ('slot0-1 buyer' if a in early else 'other')
        print(f'  transfer slot {s_} (+{s_ - r.c_slot} slots, {ts(s_)}): {sh(a)} [{role}] -> {sh(b)} {amt / 1e13:.2f}% of supply')
    if len(xs) > 6: print(f'  ... {len(xs)} transfers in total')
    cs = g[(g.isb == 0) & (g.user == r.creator) & (g.slot > r.buy_slot)]
    if len(cs): print(f'  creator first sells at slot {cs.slot.iloc[0]} ({ts(cs.slot.iloc[0])}) {cs.sol.iloc[0] / 1e9:.2f} SOL')
    print(f'  warning fires slot {e["f_" + rule]} -> our simulated sale lands slot {x.land} ({ts(x.land) if x.land == x.land else ""}): net {x.net_w:+.4f} SOL (ret {x.net_w / r.size:+.1%})')
    if e.dump_slot == e.dump_slot and e.dump_slot is not None:
        dd = g[g.slot == e.dump_slot]
        big = g[(g.slot >= e.dump_slot) & (g.slot <= e.dump_slot + 2) & (g.isb == 0)].groupby('user').sol.sum().sort_values(ascending=False)
        print(f'  dump start (price <= -20% vs entry) slot {int(e.dump_slot)} ({ts(int(e.dump_slot))}): {len(big)} sellers, {big.sum() / 1e9:.1f} SOL in 3 slots, top {sh(big.index[0]) if len(big) else "-"}')
    print(f'  real sale slot {r.sale_slot} ({ts(r.sale_slot)}), real net {r.net:+.4f} -> difference {x.dl:+.4f} SOL')
rug = R[(R.cls == 'rug') & R.used].sort_values('dl', ascending=False)
win = R[(R.cls == 'win') & R.used].sort_values('dl')
if len(rug): timeline(rug.id.iloc[len(rug) // 2], 'RUG SAVED (median saving among saved)')
if len(win): timeline(win.id.iloc[len(win) // 2], 'FALSE ALARM ON A WINNER (median loss among hit winners)')
