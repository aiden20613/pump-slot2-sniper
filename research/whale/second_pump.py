"""'Pump after the first pump': dev N1 M60 buys; instead of selling into the first whale buy, hold for a 2nd whale buy.
Recordings cover 0-180 s after create only. run: skadoosh venv python second_pump.py"""
import glob, collections, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/whale'
T = pd.read_parquet(f'{S}/launch_whale.parquet')
E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/ev/2026-*.parquet'))], ignore_index=True)
E = E.astype(dict(mid='int64', slot='int64', ets='int64', isb='int64', sol='float64', vsr='float64', vtr='float64'))
E = E.drop_duplicates(['mid', 'slot', 'ets', 'isb', 'sol', 'vsr', 'user']).sort_values(['mid', 'slot', 'vsr'], kind='stable')
E['t0'] = T.ts.values[E.mid.values]; E['dt'] = E.ets - E.t0
E = E[(E.dt >= 0) & (E.dt <= 180)]
E['cr'] = T.creator.values[E.mid.values]
T['dev4'] = T.dev_sol.round(4)
T = T.sort_values('ts', kind='stable').reset_index(drop=True)
def signals(N=1, M=60):
    sel = []; idx = collections.defaultdict(list); ts = T.ts.values; keys = T.dev4.values; wets = T.w_ets.values
    for i in range(len(T)):
        k = keys[i]
        if isinstance(k, float) and (np.isnan(k) or k == 0): continue
        prev = [j for j in idx[k] if ts[j] >= ts[i] - M * 60]
        if len(prev) >= N and any(wets[j] == wets[j] and wets[j] <= ts[i] for j in prev): sel.append(i)
        idx[k].append(i)
    return sel
sel = signals(); ts = T.ts.values; hold = T.secs.fillna(120).values; open_ = []; taken = []
for i in sel:
    open_ = [e for e in open_ if e > ts[i]]
    if len(open_) >= 5: continue
    open_.append(ts[i] + hold[i]); taken.append(i)
Eg = {m: g for m, g in E[E.mid.isin(T.mid.values[taken])].groupby('mid')}
TRAILS = (0.25, 0.4)
rows = []
for i in taken:
    r = T.iloc[i]; g = Eg.get(r.mid)
    if g is None: rows.append(dict(i=i, live=np.nan)); continue
    pre = g[g.slot <= r.trig_slot]; post = g[g.slot > r.trig_slot]
    p0 = pre.vsr.iloc[-1] / pre.vtr.iloc[-1] if len(pre) else 30 / 1073000.0
    if not len(post): rows.append(dict(i=i, live=0.0, **{f'ride{t}': 0.0 for t in TRAILS}, tp_on_whale=False, second=False)); continue
    pr = (post.vsr / post.vtr).values / p0 - 1; dt = post.dt.values
    big = (post.isb.values == 1) & (post.sol.values >= 15) & (post.user.values != post.cr.values)
    live = np.nan; li = None
    for k in range(len(pr)):
        if dt[k] > 120: break
        if pr[k] >= 0.3 or pr[k] <= -0.2: live = pr[k]; li = k; break
    if np.isnan(live): live = pr[dt <= 120][-1] if (dt <= 120).any() else 0.0
    tp_whale = li is not None and big[li] and pr[li] >= 0.3
    out = dict(i=i, live=live, tp_on_whale=bool(tp_whale), second=False)
    for t in TRAILS:
        v = live
        if tp_whale:
            peak = pr[li]; v = pr[-1]                       # default: sell at last seen price (<=180 s)
            for k in range(li + 1, len(pr)):
                peak = max(peak, pr[k])
                if big[k]: v = pr[k]; out['second'] = True; break     # sell into the 2nd whale buy
                if (1 + pr[k]) <= (1 + peak) * (1 - t): v = pr[k]; break  # trailing stop from the peak
        out[f'ride{t}'] = v
    rows.append(out)
D = pd.DataFrame(rows); D['ret'] = T.ret.values[D.i]; D['day'] = T.day.values[D.i]
ok = D.live.notna(); D = D[ok]
off = float(np.median(D.ret - D.live))
size = 0.03
def pnl(x): return size * (x + 0.006) - 0.0006
def dd(x):
    c = np.cumsum(x); return float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c)) if len(c) else 0.0
print(f'dev N1 M60 buys {len(D)}; path-vs-stored median offset {off:+.3f}; TP fired ON the whale buy: {int(D.tp_on_whale.sum())}')
w = D[D.tp_on_whale]
print(f'of those, a 2nd whale buy came within 180 s: {int(w.second.sum())} ({100*w.second.mean():.0f}%)')
print(f"ret at 1st whale (median) {w.live.median():+.2f}; ret at 2nd whale when it came (median) "
      f"{w[w.second]['ride0.25'].median():+.2f}")
print('\nat 0.03 SOL per buy (stored live ret; ride variants = live + path difference):')
print(f"{'exit':34s} {'P&L':>7s} {'drop':>6s}   by day")
for name, col in [('sell into 1st whale (live)', None)] + [(f'hold for 2nd pump, trail {int(t*100)}%', f'ride{t}') for t in TRAILS]:
    r = D.ret if col is None else D.ret + (D[col] - D.live)
    p = pnl(r.values); byd = pd.Series(p).groupby(D.day.values).sum()
    print(f"{name:34s} {p.sum():+7.2f} {dd(p):6.2f}   " + ' '.join(f'{d[5:]} {v:+.2f}' for d, v in byd.items()))
