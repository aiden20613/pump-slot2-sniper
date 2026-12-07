"""Exit-rule grid on the whale-ride backtest buys (dev N1 M60, 30 Nov - 4 Dec, max 5 open as backtest).
Each buy's price path from the recordings (0-180 s after create); exit = first event price crossing TP or SL, else the
last price at the time limit. Result = stored live ret + (variant path ret - live path ret) (corrects the path model's
offset the same way analyze.py does). P&L at 0.03 SOL. run: skadoosh venv python exits_grid.py"""
import glob, collections, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/whale'; OUT = '/root/aiden-bot/research/whale'
T = pd.read_parquet(f'{S}/launch_whale.parquet')
E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/ev/2026-*.parquet'))], ignore_index=True)
E = E.astype(dict(mid='int64', slot='int64', ets='int64', isb='int64', sol='float64', vsr='float64', vtr='float64'))
E = E.drop_duplicates(['mid', 'slot', 'ets', 'isb', 'sol', 'vsr', 'user']).sort_values(['mid', 'slot', 'vsr'], kind='stable')
E['t0'] = T.ts.values[E.mid.values]; E['dt'] = E.ets - E.t0
E = E[(E.dt >= 0) & (E.dt <= 180)]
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
paths = []
for i in taken:
    r = T.iloc[i]; g = Eg.get(r.mid)
    if g is None: paths.append(None); continue
    pre = g[g.slot <= r.trig_slot]; post = g[g.slot > r.trig_slot]
    p0 = pre.vsr.iloc[-1] / pre.vtr.iloc[-1] if len(pre) else 30 / 1073000.0
    paths.append(((post.vsr / post.vtr).values / p0 - 1, post.dt.values) if len(post) else (np.array([0.0]), np.array([0])))
def ex(pth, tp, sl, tl):
    pr, dt = pth
    for k in range(len(pr)):
        if dt[k] > tl: break
        if pr[k] >= tp or pr[k] <= -sl: return pr[k]
    m = dt <= tl
    return pr[m][-1] if m.any() else 0.0
ok = [k for k, p in enumerate(paths) if p is not None]
ret = T.ret.values[np.array(taken)[ok]]; day = T.day.values[np.array(taken)[ok]]; P = [paths[k] for k in ok]
live = np.array([ex(p, 0.3, 0.2, 120) for p in P])
size = 0.03
def dd(x):
    c = np.cumsum(x); return float(np.max(np.maximum.accumulate(np.r_[0, c])[1:] - c))
rows = []; curves = {}
for tl in (120, 180):
    for tp in (0.3, 0.5, 0.75, 1.0, 1.5, 9.0):
        for sl in (0.2, 0.4, 0.6, 9.0):
            v = np.array([ex(p, tp, sl, tl) for p in P]); r = ret + (v - live)
            pnl = size * (r + 0.006) - 0.0006
            byd = pd.Series(pnl).groupby(day).sum()
            name = f"TP {'none' if tp > 5 else f'+{int(tp*100)}%'} / SL {'none' if sl > 5 else f'-{int(sl*100)}%'} / {tl}s"
            rows.append(dict(rule=name, tl=tl, tp=tp, sl=sl, pnl=pnl.sum(), dd=dd(pnl), win=(r > 0).mean(), days_pos=int((byd > 0).sum()),
                             worst_day=byd.min(), best_day=byd.max()))
            curves[name] = np.cumsum(pnl)
R = pd.DataFrame(rows).sort_values('pnl', ascending=False)
R.to_csv(f'{OUT}/exits_grid.csv', index=False)
print(f'buys {len(P)} (of {len(taken)}), 0.03 SOL each, 30 Nov - 4 Dec; P&L SOL, worst drop SOL, win share, winning days of 5, worst/best day')
for _, x in R.iterrows():
    print(f"{x.rule:32s} {x.pnl:+6.2f}  drop {x.dd:4.2f}  win {100*x.win:3.0f}%  {x.days_pos}/5  worst {x.worst_day:+.2f} best {x.best_day:+.2f}")
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
show = ['TP +30% / SL -20% / 120s'] + [r for r in R.rule if r != 'TP +30% / SL -20% / 120s'][:4] + ['TP +100% / SL -60% / 120s', 'TP +100% / SL -60% / 180s']
show = list(dict.fromkeys(show))
tsb = T.ts.values[np.array(taken)[ok]]
fig, ax = plt.subplots(figsize=(13, 6.5))
for k, n in enumerate(show):
    x = R[R.rule == n].iloc[0]
    ax.plot(pd.to_datetime(tsb, unit='s'), curves[n], lw=2.6 if k == 0 else 1.5, color='black' if k == 0 else None,
            label=f"{n}{'  (live now)' if k == 0 else ''}: {x.pnl:+.2f} SOL, drop {x.dd:.2f}")
ax.axhline(0, color='k', lw=.5); ax.grid(alpha=.3); ax.legend(fontsize=9, loc='upper left'); ax.set_ylabel('cumulative SOL at 0.03 / buy')
ax.set_title('Whale bot rule (dev N1 M60), backtest 30 Nov - 4 Dec: exit rules compared (recordings 0-180 s)')
plt.tight_layout(); plt.savefig(f'{OUT}/pnl_exits_grid.png', dpi=100)
