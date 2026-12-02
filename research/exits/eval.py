"""Evaluate the exit grid on the F1 picks (tiers sizing), 4 seeds, TUNE 30 Oct-16 Nov / TEST 17-25 Nov (+26 Nov live
picks, 1 model). Also the max-5-open cap (skip a buy while 5 are open). Writes research/exits/grid.csv, cum.parquet."""
import numpy as np, pandas as pd, heapq, sys
S = '/root/.hermes/cache/scratch/exits'; O = '/root/aiden-bot/research/exits'
EDGES = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MULT = np.array([0.5, 1, 1, 1, 2])
TUNE = ('2026-10-30', '2026-11-16'); TEST = ('2026-11-17', '2026-11-25'); D26 = ('2026-11-26', '2026-11-26')
P = pd.read_parquet(f'{O}/picks.parquet'); T = pd.read_parquet(f'{S}/targets.parquet')
P = P.merge(T[['mint', 'mid']], on='mint'); P['ts'] = P.ts.astype(float)
P['size'] = 0.0425 * MULT[np.searchsorted(EDGES, (P.s - P.cut).to_numpy(), 'left')]
R = pd.read_parquet(f'{S}/res.parquet'); RU = pd.read_csv(f'{S}/rules.csv')
diag = R[R.rule == -1].set_index('mid'); R = R[R.rule >= 0]
r0 = R[R.rule == 0].set_index('mid')
P['sim0'] = P.mid.map(r0.ret); P['has_path'] = P.sim0.notna()
d = (P.sim0 - P.ret).abs()
print(f'paths for {P.has_path.mean()*100:.2f}% of picks; sim(+30/-20/120 s) == stored ret (|diff|<1e-9): {(d < 1e-9).mean()*100:.2f}%, '
      f'<0.1pt: {(d < 1e-3).mean()*100:.2f}%; mean sim {P.sim0.mean()*100:.3f}% vs stored {P.ret.mean()*100:.3f}%')
bad = P[d >= 1e-3].drop_duplicates('mint'); print('mismatching mints', len(bad), 'of them hole', int(bad.hole.sum()) if 'hole' in bad else '')
bad[['mint', 'day', 'ret', 'sim0', 'why', 'secs']].head(12).to_csv(f'{O}/mismatch_sample.csv', index=False)

def stats(day, sol, ret, secs, pdays):
    if len(sol) == 0: return dict(sol_day=0, dd=0, worst=0, win=np.nan, avg_win=np.nan, avg_loss=np.nan, rug=np.nan, hold=np.nan, n=0)
    c = np.cumsum(sol); dd = float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min()))
    dsum = pd.Series(sol).groupby(day).sum().reindex(pdays).fillna(0)
    return dict(sol_day=sol.sum() / len(pdays), dd=dd, worst=float(dsum.min()), win=(ret > 0).mean(), avg_win=ret[ret > 0].mean(),
                avg_loss=ret[ret <= 0].mean(), rug=(ret < -0.4).mean(), hold=secs.mean(), n=len(sol) / len(pdays))

def cap_keep(ts, secs, k=5):
    keep = np.ones(len(ts), bool); h = []
    for i in range(len(ts)):
        t = ts[i] + 0.5
        while h and h[0] <= t: heapq.heappop(h)
        if len(h) >= k: keep[i] = False; continue
        heapq.heappush(h, ts[i] + 0.5 + secs[i])
    return keep

USE_STORED0 = '--stored0' in sys.argv     # sanity: rule 0 with the stored ret instead of the re-simulation
rows = []; cum = []
SAVE = set(range(len(RU)))
for fill in ('slot', 'next'):
    for j in RU.rule:
        rr = R[R.rule == j].set_index('mid')
        rc = 'ret' if fill == 'slot' else 'ret_next'; sc = 'secs' if fill == 'slot' else 'secs_next'
        Q = P.copy()
        Q['r'] = Q.mid.map(rr[rc]); Q['sec'] = Q.mid.map(rr[sc]); Q['grad'] = Q.mid.map(rr['grad'])
        # picks without any recorded trade after launch: book the stored ret (no path to re-simulate)
        Q['r'] = Q.r.fillna(Q.ret); Q['sec'] = Q.sec.fillna(Q.secs); Q['grad'] = Q.grad.fillna(False)
        if USE_STORED0 and j == 0: Q['r'] = Q.ret
        Q['sol'] = Q['size'] * (Q.r + 0.006) - 0.0006
        for seed, Y in Q.groupby('seed'):
            Y = Y.sort_values('ts')
            keep = cap_keep(Y.ts.to_numpy(), Y.sec.to_numpy())
            for per, (a, b) in (('TUNE', TUNE), ('TEST', TEST), ('D26', D26)):
                m = ((Y.day >= a) & (Y.day <= b)).to_numpy()
                if not m.any(): continue
                pdays = sorted(Y.day[m].unique())
                for cap in (False, True):
                    mm = m & keep if cap else m
                    K = Y[mm]
                    st = stats(K.day.to_numpy(), K.sol.to_numpy(), K.r.to_numpy(), K.sec.to_numpy(), pdays)
                    st.update(rule=j, name=RU.name[j], fill=fill, seed=seed, period=per, cap=cap, grad=K.grad.mean(),
                              lost_day=(m.sum() - mm.sum()) / len(pdays))
                    rows.append(st)
            if fill == 'slot':
                cum.append(Y[['seed', 'ts', 'day', 'sol']].assign(rule=j))
G = pd.DataFrame(rows); G.to_csv(f'{O}/grid_runs.csv', index=False)
pd.concat(cum).to_parquet(f'{S}/cum.parquet')
# seed summary (seeds 1-4): mean + worst-seed DD
A = G[G.seed > 0].groupby(['rule', 'name', 'fill', 'period', 'cap']).agg(
    sol_day=('sol_day', 'mean'), dd=('dd', 'mean'), dd_worst=('dd', 'min'), worst_day=('worst', 'mean'), win=('win', 'mean'),
    avg_win=('avg_win', 'mean'), avg_loss=('avg_loss', 'mean'), rug=('rug', 'mean'), hold=('hold', 'mean'), buys_day=('n', 'mean'),
    lost_day=('lost_day', 'mean'), grad=('grad', 'mean')).reset_index()
W = A.pivot_table(index=['rule', 'name', 'fill', 'cap'], columns='period', values=[c for c in A.columns if c not in ('rule', 'name', 'fill', 'period', 'cap')])
W.columns = [f'{p}_{c}' for c, p in W.columns]; W = W.reset_index()
d26 = G[(G.period == 'D26')][['rule', 'fill', 'cap', 'sol_day', 'dd']].rename(columns={'sol_day': 'D26_sol', 'dd': 'D26_dd'})
W = W.merge(d26, on=['rule', 'fill', 'cap'], how='left')
W.to_csv(f'{O}/grid.csv', index=False)
b = W[(W.rule == 0) & (W.fill == 'slot') & (~W.cap)].iloc[0]
print(f"BASELINE re-sim +30/-20/120s tiers: TEST {b.TEST_sol_day:+.3f} SOL/day DD {b.TEST_dd:+.3f} (worst seed {b.TEST_dd_worst:+.3f}); "
      f"TUNE {b.TUNE_sol_day:+.3f} DD {b.TUNE_dd:+.3f} (worst {b.TUNE_dd_worst:+.3f})")
