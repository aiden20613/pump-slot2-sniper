"""parity.py REPLAY.jsonl [REPLAY2.jsonl ...]: aiden-live whale-replay output vs research/whale/analyze.py (dev N1 M60).
Checks (on the backtest's universe T = scratch/whale/targets.parquet, 30 Nov - 4 Dec):
  1 universe: replay decisions vs T (mint, t0, trig_slot, dev_sol exact)
  2 whales: replay first-whale time per launch vs analyze.py w_ets (launch_whale.parquet)
  3 buy signals (before max-open): replay buy flags vs signals('dev4', 1, 60) by mint, mismatches with reasons
  4 max-5-open buy list: analyze.run() on both signal lists (hold = stored secs, ret = stored slot-2 ret)
run: /root/skadoosh-pump/.venv/bin/python parity.py OUT/*.jsonl > PARITY.txt"""
import sys, json, collections
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/whale'
T = pd.read_parquet(f'{S}/launch_whale.parquet')  # T + w_ets etc, mid order
T['dev4'] = T.dev_sol.round(4)
dec, wh = [], []
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l)
        (dec if r['type'] == 'dec' else wh).append(r)
D = pd.DataFrame(dec).drop_duplicates('mint', keep='first')
W = pd.DataFrame(wh)
print(f'replay: {len(D)} decisions, {len(W)} first-whale events, {int(D.buy.sum())} buy signals (all hours read)')
# ---- 1 universe
Ts = T.sort_values('ts', kind='stable').reset_index(drop=True)
m = Ts.merge(D, on='mint', how='left', suffixes=('', '_r'))
seen = m.t0.notna()
print(f'\n1) UNIVERSE: backtest launches {len(Ts)}, decided by the replay {int(seen.sum())} ({100*seen.mean():.3f}%)')
mm = m[seen]
for c, cr in (('ts', 't0'), ('trig_slot', 'trig_slot_r'), ('dev_sol', 'dev_sol_r')):
    eq = (mm[c].values == mm[cr].values) | (pd.isna(mm[c]).values & pd.isna(mm[cr]).values)
    print(f'   {c} equal: {int(eq.sum())}/{len(mm)}')
lo, hi = Ts.ts.min(), Ts.ts.max()
extra = D[(D.t0 >= lo) & (D.t0 <= hi) & ~D.mint.isin(Ts.mint)]
print(f'   replay decisions inside the window but not in T: {len(extra)}')
# ---- 2 whales
fw = W.sort_values(['mint', 'slot', 'ets']).groupby('mint').first() if len(W) else pd.DataFrame(columns=['ets'])
Ts['r_wets'] = fw.ets.reindex(Ts.mint).values
a, b = Ts.w_ets.notna(), pd.notna(Ts.r_wets)
same = a & b & (Ts.w_ets == Ts.r_wets)
print(f'\n2) WHALES: backtest whale launches {int(a.sum())}, replay {int(b.sum())}, same launch + same time {int(same.sum())}; '
      f'only backtest {int((a & ~b).sum())}, only replay {int((~a & b).sum())}, both but time differs {int((a & b & ~same).sum())}')
# ---- 3 signals, exactly analyze.signals('dev4', 1, 60) on T
def signals(N=1, M=60):
    sel = []; idx = collections.defaultdict(list)
    ts = Ts.ts.values; keys = Ts.dev4.values; wets = Ts.w_ets.values
    for i in range(len(Ts)):
        k = keys[i]
        if np.isnan(k) or k == 0: continue
        prev = [j for j in idx[k] if ts[j] >= ts[i] - M * 60]
        if len(prev) >= N and any(wets[j] == wets[j] and wets[j] <= ts[i] for j in prev): sel.append(i)
        idx[k].append(i)
    return sel
bt = signals()
Ts['bt'] = False; Ts.loc[bt, 'bt'] = True
Ts['rp'] = Ts.mint.map(dict(zip(D.mint, D.buy))).fillna(False).astype(bool)
agree = (Ts.bt == Ts.rp)
both, ob, orp = int((Ts.bt & Ts.rp).sum()), int((Ts.bt & ~Ts.rp).sum()), int((~Ts.bt & Ts.rp).sum())
print(f'\n3) BUY SIGNALS (before max open): backtest {int(Ts.bt.sum())}, replay {int(Ts.rp.sum())}, both {both}, only backtest {ob}, only replay {orp}')
print(f'   match on the backtest\'s signals: {100*both/max(1,int(Ts.bt.sum())):.2f}%   (all {len(Ts)} launches agree: {100*agree.mean():.3f}%)')
day0 = lo - lo % 86400
def reason(r):
    if r.ts < day0 + 3600 + 180 and r.rp and not r.bt: return 'warm-up: replay knows 29 Nov launches/whales, T starts 30 Nov 00:00'
    if pd.isna(r.t0_r) if 't0_r' in r else False: return 'not decided by replay'
    d = D[D.mint == r.mint]
    by = d.by.iloc[0] if len(d) else None
    if r.rp and not r.bt and by is not None:
        j = Ts[Ts.mint == by]
        if not len(j): return f'triggering launch {by[:8]} not in T (created before 30 Nov / not in table)'
        j = j.iloc[0]
        if pd.isna(j.w_ets): return f'backtest has no whale on {by[:8]} (replay whale {d.w_ets.iloc[0]})'
        return f'backtest whale on {by[:8]} at {int(j.w_ets)} > t0 {r.ts}? replay {d.w_ets.iloc[0]}'
    if r.bt and not r.rp:
        prev = Ts[(Ts.dev4 == r.dev4) & (Ts.ts >= r.ts - 3600) & (Ts.ts <= r.ts) & (Ts.mint != r.mint) & (Ts.w_ets <= r.ts)]
        if len(prev):
            p = prev.iloc[0]
            return (f'backtest trigger {p.mint[:8]} whale at {int(p.w_ets)} (launch t0 {r.ts}, dt {int(r.ts - p.w_ets)} s); replay whale on it: '
                    f'{Ts.r_wets[Ts.mint == p.mint].iloc[0]}')
    return '?'
mis = Ts[~agree].copy()
mis['reason'] = [reason(r) for _, r in mis.iterrows()]
print(f'   mismatches ({len(mis)}):')
for _, r in mis.iterrows():
    print(f'     {r.mint} t0 {r.ts} {pd.to_datetime(r.ts, unit="s")} dev4 {r.dev4} bt {r.bt} replay {r.rp}: {r.reason}')
# ---- 4 max 5 open (analyze.run)
def run(sel, hold):
    ts = Ts.ts.values; open_ = []; taken = []
    for i in sel:
        open_ = [e for e in open_ if e > ts[i]]
        if len(open_) >= 5: continue
        open_.append(ts[i] + hold[i]); taken.append(i)
    return taken
hold = Ts.secs.fillna(120).values
tb = run(bt, hold); tr = run(list(np.flatnonzero(Ts.rp.values)), hold)
sb, sr = set(Ts.mint.values[tb]), set(Ts.mint.values[tr])
pnl = lambda ix, size: float((size * (Ts.ret.values[ix] + 0.006) - 0.0006).sum())
print(f'\n4) MAX 5 OPEN: backtest buys {len(tb)}, replay {len(tr)}, both {len(sb & sr)}, only backtest {len(sb - sr)}, only replay {len(sr - sb)}; '
      f'match {100*len(sb & sr)/max(1,len(sb)):.2f}%')
print(f'   P&L at 0.05: backtest {pnl(tb, 0.05):+.3f} SOL, replay {pnl(tr, 0.05):+.3f} SOL;  at 0.03: {pnl(tb, 0.03):+.3f} / {pnl(tr, 0.03):+.3f}')
pd.DataFrame({'mint': Ts.mint.values[tr], 'ts': Ts.ts.values[tr], 'name': Ts.name.values[tr], 'dev4': Ts.dev4.values[tr], 'ret': Ts.ret.values[tr]}).to_csv(
    '/root/aiden-bot/research/live/whale/replay_buys_max5.csv', index=False)
nb = Ts[a & ~b]
print(f'\n   whales only in the backtest: {len(nb)}, of them on launches with dev4 0/NaN (never indexed, never used by the rule): '
      f'{int(((nb.dev4 == 0) | nb.dev4.isna()).sum())}')
