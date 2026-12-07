"""parity_c2.py LABEL REPLAYDIR: target-whalec2 whale-replay --links (c2 verdict per decision) vs research/walletlink/pit
pit_bt_ext.py (ext/linked_pit_ext.parquet: selA = live rule, selC2 = c2, both BEFORE max open; 30 Nov - 6 Dec 22:37).
Prints: universe, rule-a agreement, c2 agreement by mint (+ every mismatch with its reason), max-5-open buys + P&L at
0.03 (pit_bt run(): stored slot-2 ret, hold = stored secs). Writes REPLAYDIR/c2_cmp.parquet.
run: skadoosh python parity_c2.py P1 /root/.hermes/cache/scratch/whalec2/rp_P1"""
import sys, glob, json, collections
import numpy as np, pandas as pd
LAB, RP = sys.argv[1], sys.argv[2]
S = '/root/.hermes/cache/scratch/walletlink/pit'
T = pd.read_parquet(f'{S}/ext/linked_pit_ext.parquet').sort_values(['ts'], kind='stable').reset_index(drop=True)
S0 = pd.read_parquet(f'{S}/ext/s0.parquet'); S0 = S0[S0.isb == 1]
P = pd.read_parquet(f'{S}/ext/launch_pit.parquet', columns=['mid', 'mint', 'creator', 'slot'])
parts_bt = collections.defaultdict(set)
m2 = dict(zip(P.mid, P.mint))
for m, u in zip(S0.mid.values, S0.user.values): parts_bt[m2[m]].add(u)
for m, cr in zip(P.mint.values, P.creator.values): parts_bt[m].add(cr)
rows = {}
for f in sorted(glob.glob(f'{RP}/*.jsonl')):
    for l in open(f):
        r = json.loads(l)
        if r['type'] == 'dec' and r['mint'] not in rows: rows[r['mint']] = r
D = pd.DataFrame(rows.values())
lo, hi = T.ts.min(), T.ts.max()
print(f'== {LAB}: replay decisions {len(D)}; backtest launches {len(T)} ({pd.to_datetime(lo, unit="s")} .. {pd.to_datetime(hi, unit="s")})')
T['rp_seen'] = T.mint.isin(D.mint)
print(f'universe: {int(T.rp_seen.sum())}/{len(T)} backtest launches decided by the replay')
d = D.set_index('mint')
T['rp_buy'] = T.mint.map(d.buy).fillna(False).astype(bool)
T['rp_c2'] = T.mint.map(d.c2 if 'c2' in d else pd.Series(dtype=bool)).fillna(False).astype(bool)
for a, b, nm in (('selA', 'rp_buy', 'rule a (live rule)'), ('selC2', 'rp_c2', 'c2')):
    both = int((T[a] & T[b]).sum()); ob = int((T[a] & ~T[b]).sum()); orp = int((~T[a] & T[b]).sum())
    print(f'{nm}: backtest {int(T[a].sum())}, replay {int(T[b].sum())}, both {both}, only backtest {ob}, only replay {orp}; '
          f'match {100*both/max(1,int(T[a].sum())):.2f}% of backtest signals, Jaccard {100*both/max(1,both+ob+orp):.2f}%')
# mismatch reasons for c2
def reason(r):
    x = rows.get(r.mint)
    if x is None: return 'not decided by the replay'
    if not r.selA and r.rp_buy: return 'rule a differs: replay signal, backtest none'
    if r.selA and not r.rp_buy: return 'rule a differs: backtest signal, replay none'
    pr = set(x.get('parts') or []); pb = parts_bt[r.mint]
    tr = set(x.get('trig') or []); tb = set((r.trig_w or '').split(',')) - {''}
    s = []
    if pr != pb: s.append(f'participants differ (replay {len(pr)}, backtest {len(pb)}, only replay {len(pr-pb)}, only backtest {len(pb-pr)})')
    if tr != tb: s.append(f'trigger whales differ (replay {sorted(w[:6] for w in tr)}, backtest {sorted(w[:6] for w in tb)})')
    if not s: s.append('same participants + triggers: cluster (link file) differs')
    return '; '.join(s)
mis = T[(T.selC2 != T.rp_c2)].copy()
mis['why'] = [reason(r) for r in mis.itertuples()]
print(f'c2 mismatches: {len(mis)}')
for r in mis.itertuples():
    x = rows.get(r.mint, {})
    print(f'  {r.mint[:10]} {pd.to_datetime(r.ts, unit="s")} bt={bool(r.selC2)} rp={bool(r.rp_c2)} via={(x.get("link") or {}).get("wallet", "")} {r.why}')
# max 5 open + P&L (pit_bt run())
ts = T.ts.values; retv = T.ret.values; hold = T.secs.fillna(120).values; day = T.day.values
def run(sel, size=0.03):
    open_ = []; out = []
    for i in sorted(sel):
        if retv[i] != retv[i]: continue
        open_ = [x for x in open_ if x > ts[i]]
        if len(open_) >= 5: continue
        open_.append(ts[i] + hold[i]); out.append(i)
    out = np.array(out, int); p = size * (retv[out] + 0.006) - 0.0006
    return out, p
def st(out, p):
    c = np.cumsum(p); dd = float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c)) if len(c) else 0.0
    return f'{len(out)} buys, P&L {p.sum():+.3f} SOL at 0.03, max drop {dd:.3f}'
ob, pb = run(np.flatnonzero(T.selC2.values)); orp, pr = run(np.flatnonzero(T.rp_c2.values))
print('max 5 open: backtest c2', st(ob, pb), '| replay c2', st(orp, pr), '| same buys', len(set(ob) & set(orp)))
for per, m in (('30 Nov-4 Dec', day < '2026-12-05'), ('5 Dec-6 Dec', day >= '2026-12-05')):
    sb = set(np.flatnonzero(T.selC2.values & m)); sr = set(np.flatnonzero(T.rp_c2.values & m))
    print(f'  {per}: c2 signals backtest {len(sb)} replay {len(sr)} both {len(sb & sr)} ({100*len(sb & sr)/max(1,len(sb)):.2f}%)')
if 'link' in d:
    us = [x['us'] for x in d.link.dropna()]
    print(f'link check time (replay, us): p50 {np.percentile(us, 50):.2f} p99 {np.percentile(us, 99):.2f} max {max(us):.1f} (n {len(us)})')
T[['mint', 'ts', 'day', 'selA', 'selC2', 'rp_buy', 'rp_c2', 'ret', 'secs']].to_parquet(f'{RP}/c2_cmp.parquet')
mis[['mint', 'ts', 'selC2', 'rp_c2', 'why']].to_csv(f'{RP}/c2_mismatch.csv', index=False)
