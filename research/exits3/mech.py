"""Mechanics of tighter exits on the current F1 picks (unique mints, 4 seeds, 30 Oct-25 Nov), from sim3 results:
TP: coins sold at a tighter TP that would have reached +30 (smaller win) vs coins that hit the tighter TP but not +30 and then
fell (rescued). SL: coins stopped at -10/-15 that the -20 stop would have let recover to a profit (false stops) vs slow losers
saved. Hold: coins timed out at 30/60 s vs their 120 s result. Plus one example coin each with its price path."""
import glob, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/exits'); sys.path.insert(0, '/root/aiden-bot/research/exits3')
from sim import exec_order, INIT_VSR, INIT_VTR, HOLE
S = '/root/aiden-bot/research/exits3/cache'; RW = '/root/aiden-bot/research/rugwave'
P = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{RW}/scores/F1_s*_*.parquet')]); P = P[P.s >= P.cut]
mints = P.mint.unique()
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'mint', 'ts', 'slot', 'day', 'name'] if False else ['mid', 'mint', 'ts', 'slot', 'day'])
T = T[T.mint.isin(mints)]
SM = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/sim/*.parquet')) if '2026-10-30' <= f[-18:-8] <= '2026-11-25'])
X = T.merge(SM, on='mid')
print('unique picks', len(mints), 'with sim', len(X))
r = lambda c: X[f'ret_{c}'].to_numpy(); w = lambda c: X[f'why_{c}'].to_numpy(); sec = lambda c: X[f'secs_{c}'].to_numpy()
NOW = 't30s20h120'; n = len(X)
print('\n== NOW +30/-20/120: TP %.1f%%  SL %.1f%%  time-out %.1f%%; mean ret %+.2f%%' % ((w(NOW) == 0).mean()*100, (w(NOW) == 1).mean()*100, (w(NOW) == 2).mean()*100, r(NOW).mean()*100))
sl_now = w(NOW) == 1
print('stop-losses at -20: avg sale %+.1f%%, share sold worse than -30%% (gapped) %.1f%%' % (r(NOW)[sl_now].mean()*100, (r(NOW)[sl_now] < -0.30).mean()*100))
print('\n== tighter TP (SL -20, 120 s)')
for tp in (15, 20, 25, 40):
    c = f't{tp}s20h120'; d = r(c) - r(NOW)
    a = (w(c) == 0) & (w(NOW) == 0) if tp < 30 else (w(c) == 0) & (w(NOW) == 0)
    if tp < 30:
        cut = (w(c) == 0) & (w(NOW) == 0)          # would have reached +30 anyway: win capped
        resc = (w(c) == 0) & (w(NOW) != 0)          # hit tighter TP, never +30: rescued
        print(f'TP+{tp}: TP hits {(w(c)==0).mean()*100:.1f}% (now {(w(NOW)==0).mean()*100:.1f}%); capped winners {cut.mean()*100:.1f}% of picks, avg {d[cut].mean()*100:+.1f} pt each; '
              f'rescued {resc.mean()*100:.1f}%, avg {d[resc].mean()*100:+.1f} pt each; net {d.mean()*100:+.2f} pt/buy')
    else:
        more = (w(NOW) == 0) & (w(c) == 0); lost = (w(NOW) == 0) & (w(c) != 0)
        print(f'TP+{tp}: TP hits {(w(c)==0).mean()*100:.1f}%; bigger wins {more.mean()*100:.1f}% avg {d[more].mean()*100:+.1f} pt; '
              f'reached +30 not +40 and fell back {lost.mean()*100:.1f}% avg {d[lost].mean()*100:+.1f} pt; net {d.mean()*100:+.2f} pt/buy')
print('\n== tighter SL (TP +30, 120 s)')
for sl in (10, 15, 30):
    c = f't30s{sl}h120'; d = r(c) - r(NOW)
    if sl < 20:
        st = w(c) == 1
        false = st & (r(NOW) > 0)                    # stopped, but the -20 rule ended in profit
        saved = st & (d > 0)
        same = st & (np.abs(d) < 0.005)
        print(f'SL-{sl}: stops {st.mean()*100:.1f}% (now {(w(NOW)==1).mean()*100:.1f}%), avg stop sale {r(c)[st].mean()*100:+.1f}%; '
              f'false stops (now ends in profit) {false.mean()*100:.1f}% of picks, avg {d[false].mean()*100:+.1f} pt each; '
              f'saved (slow losers) {saved.mean()*100:.1f}% avg {d[saved].mean()*100:+.1f} pt; same result (gaps) {same.mean()*100:.1f}%; net {d.mean()*100:+.2f} pt/buy')
    else:
        print(f'SL-{sl}: net {d.mean()*100:+.2f} pt/buy, stops {(w(c)==1).mean()*100:.1f}%')
print('\n== shorter hold (+30/-20)')
for h in (30, 60):
    c = f't30s20h{h}'; d = r(c) - r(NOW); to = w(c) == 2
    later_tp = to & (w(NOW) == 0); later_sl = to & (w(NOW) == 1)
    print(f'hold {h}s: timed out {to.mean()*100:.1f}% of picks, sold at avg {r(c)[to].mean()*100:+.1f}%; of them later TP {later_tp.sum()/to.sum()*100:.0f}% '
          f'(avg {d[later_tp].mean()*100:+.1f} pt), later SL {later_sl.sum()/to.sum()*100:.0f}% (avg {d[later_sl].mean()*100:+.1f} pt); net {d.mean()*100:+.2f} pt/buy; '
          f'avg hold {sec(c).mean():.0f}s vs {sec(NOW).mean():.0f}s')

def path(row):
    day = row.day; nd = (pd.Timestamp(day) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
    hh = pd.Timestamp(row.ts, unit='s').hour
    fs = [f'{S}/tr/{day}_{h:02d}.parquet' for h in (hh, hh + 1) if h < 24] + ([f'{S}/tr/{nd}_00.parquet'] if hh == 23 else [])
    D = pd.concat([pd.read_parquet(f) for f in fs if __import__('os').path.exists(f)])
    D = D[D.mid == row.mid].drop_duplicates(['mid', 'slot', 'isb', 'sol', 'tok', 'vsr', 'vtr'])
    D['rel'] = D.slot - row.slot; D['rts'] = D.ets - int(row.ts); D = D[(D.rel >= 0) & (D.rts <= 130)]
    D['rms'] = D.recv // 1000; D = exec_order(D.sort_values(['rel', 'rms', 'seq']))
    rel = D.rel.to_numpy(); vsr = D.vsr.to_numpy(float); vtr = D.vtr.to_numpy(float); rts = D.rts.to_numpy()
    e = np.nonzero(rel <= 2)[0][-1]; px = (vsr / vtr) / (vsr[e] / vtr[e])
    # summary: price multiple at each second mark (last trade at or before)
    out = []
    for t in (5, 10, 20, 30, 45, 60, 90, 120):
        k = np.nonzero(rts[e + 1:] <= t)[0]
        out.append(f'{t}s {px[e + 1 + k[-1]] - 1:+.0%}' if len(k) else f'{t}s -')
    lo = px[e + 1:][rts[e + 1:] <= 120]
    return ' | '.join(out) + f' | min {lo.min() - 1:+.0%} max {lo.max() - 1:+.0%}' if len(lo) else 'no trades'

def show(lab, m, codes):
    idx = np.nonzero(m)[0]
    if not len(idx): print(lab, 'none'); return
    rng = np.random.default_rng(7); i = idx[rng.integers(len(idx))]; row = X.iloc[i]
    print(f'\n{lab}: {row.mint} ({row.day})')
    for c in codes: print(f'   {c}: ret {row[f"ret_{c}"]*100:+.1f}%  why {["TP","SL","time"][int(row[f"why_{c}"])]}  sold at {row[f"secs_{c}"]:.0f}s')
    print('   path from our entry:', path(row))
show('EX TP capped (TP+20 sold, would have hit +30)', (w('t20s20h120') == 0) & (w(NOW) == 0) & (r(NOW) > 0.25) & (r('t20s20h120') < 0.2), ['t20s20h120', NOW])
show('EX TP rescued (hit +20, never +30, then stop)', (w('t20s20h120') == 0) & (w(NOW) == 1), ['t20s20h120', NOW])
show('EX false stop (-10 stop, coin recovered to +30)', (w('t30s10h120') == 1) & (w(NOW) == 0) & (sec('t30s10h120') > 3), ['t30s10h120', NOW])
show('EX slow loser saved by -10', (w('t30s10h120') == 1) & (w(NOW) == 1) & (r('t30s10h120') - r(NOW) > 0.08) & (r('t30s10h120') > -0.15), ['t30s10h120', NOW])
show('EX gap (same loss at -10 and -20)', (w('t30s10h120') == 1) & (w(NOW) == 1) & (np.abs(r('t30s10h120') - r(NOW)) < 0.001) & (r(NOW) < -0.5), ['t30s10h120', NOW])
show('EX 30s hold cut a late winner', (w('t30s20h30') == 2) & (w(NOW) == 0) & (sec(NOW) > 45), ['t30s20h30', NOW])
show('EX 30s hold escaped a late loser', (w('t30s20h30') == 2) & (w(NOW) == 1) & (sec(NOW) > 45) & (r('t30s20h30') > -0.1), ['t30s20h30', NOW])
