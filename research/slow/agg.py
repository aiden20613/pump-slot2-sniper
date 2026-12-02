# Aggregate per-launch curve paths: milestones, jumps, early-minute stats, grid path, exit sims.
import glob, json
import numpy as np, pandas as pd

O = '/root/.hermes/cache/scratch/slow'
L = pd.read_parquet(f'{O}/launches.parquet', columns=['mid', 'mint', 'ts', 'slot', 'creator'])
fs = sorted(glob.glob(f'{O}/tr/*.parquet'))
T = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
print('rows', len(T), 'files', len(fs), flush=True)
T = T.merge(L[['mid', 'ts', 'slot']].rename(columns={'ts': 'ts0', 'slot': 'slot0'}), on='mid')
T['t'] = T.ets - T.ts0
T = T[(T.t >= -5) & (T.t <= 21600) & (T.slot >= T.slot0)]
T['rs'] = T.vsr / 1e9 - 30.0
T = T.reset_index(drop=True)
T['ord'] = np.arange(len(T))
T = T.sort_values(['mid', 'slot', 'ord'], kind='stable').reset_index(drop=True)
T['t'] = T.t.clip(lower=0)
print('kept', len(T), flush=True)

R = pd.DataFrame({'mid': L.mid})
g = T.groupby('mid')
R = R.merge(g.agg(n_tr=('rs', 'size'), max_rs=('rs', 'max'), last_t=('t', 'max')).reset_index(), on='mid', how='left')
# time of max
im = g.rs.idxmax()
R = R.merge(pd.DataFrame({'mid': im.index, 't_max': T.t.values[im.values]}), on='mid', how='left')

# end-of-slot series
S = T.groupby(['mid', 'slot'], sort=True).agg(rs=('rs', 'last'), t=('t', 'first')).reset_index()
S['prev'] = S.groupby('mid').rs.shift(1).fillna(0.0)
S['jump'] = S.rs - S.prev
S['cj'] = S.groupby('mid').jump.cummax()
for X, nm in [(10, '10'), (25, '25'), (50, '50'), (84, 'grad')]:
    c = S[S.rs >= X].groupby('mid').head(1)
    c = c.assign(**{f't{nm}': c.t, f'js{nm}': c.cj / c.rs})[['mid', f't{nm}', f'js{nm}']]
    R = R.merge(c, on='mid', how='left')

# early-minute stats
for W in (60, 180, 300):
    E = T[T.t <= W]
    b = E[E.isb == 1]
    s = E[E.isb == 0]
    eb = b.groupby('mid').agg(**{f'nb_{W}': ('user', 'size'), f'ub_{W}': ('user', 'nunique'), f'bsol_{W}': ('sol', 'sum')})
    es = s.groupby('mid').agg(**{f'ns_{W}': ('user', 'size'), f'us_{W}': ('user', 'nunique'), f'ssol_{W}': ('sol', 'sum')})
    rep = b.groupby(['mid', 'user']).size()
    rep = (rep >= 2).groupby(level=0).sum().rename(f'rep_{W}')
    er = E.groupby('mid').agg(**{f'rs_{W}': ('rs', 'last'), f'mx_{W}': ('rs', 'max')})
    for x in (eb, es, rep.to_frame(), er):
        R = R.merge(x.reset_index(), on='mid', how='left')
    for c in (f'nb_{W}', f'ub_{W}', f'bsol_{W}', f'ns_{W}', f'us_{W}', f'ssol_{W}', f'rep_{W}', f'rs_{W}', f'mx_{W}'):
        R[c] = R[c].fillna(0)
    R[f'bsol_{W}'] /= 1e9
    R[f'ssol_{W}'] /= 1e9

# grid path (last value at or before g)
GRID = [0, 1, 2, 5, 10, 20, 30, 60, 90, 120, 180, 300, 450, 600, 900, 1200, 1800, 2700, 3600, 5400, 7200, 10800, 14400, 21600]
for G in GRID:
    v = T[T.t <= G].groupby('mid').rs.last()
    R[f'p_{G}'] = R.mid.map(v).fillna(0.0)

# exit sims from the slot-2 entry (price ~ (rs+30)^2)
sl0 = L.set_index('mid').slot
mids = T.mid.values
starts = np.r_[0, np.flatnonzero(np.diff(mids)) + 1]
ends = np.r_[starts[1:], len(T)]
rows = []
rsv, tv, slv = T.rs.values, T.t.values, T.slot.values
for a, e in zip(starts, ends):
    m = mids[a]
    s0 = sl0[m]
    seg_sl = slv[a:e]
    k = np.searchsorted(seg_sl, s0 + 2, side='right')  # first trade after entry slot
    if k == 0:
        continue
    pe = (rsv[a + k - 1] + 30) ** 2
    te = tv[a + k - 1]
    r = (rsv[a + k:e] + 30) ** 2 / pe - 1
    t = tv[a + k:e] - te
    out = {'mid': m, 'entry_rs': rsv[a + k - 1]}

    def rule(tp, sl, lim):
        for i in range(len(r)):
            if t[i] > lim:
                return (r[i - 1] if i > 0 else 0.0)
            if tp is not None and r[i] >= tp:
                return r[i]
            if sl is not None and r[i] <= sl:
                return r[i]
        return r[-1] if len(r) else 0.0

    out['x_now'] = rule(0.30, -0.20, 120)
    out['x_tp100_sl20_30m'] = rule(1.0, -0.20, 1800)
    out['x_tp100_30m'] = rule(1.0, None, 1800)
    out['x_hold30m'] = rule(None, None, 1800)
    out['x_hold6h'] = r[-1] if len(r) else 0.0
    # entry at minute 5 (last trade at t<=300 s), for causal early-selection checks
    seg_t = tv[a:e]
    k5 = np.searchsorted(seg_t, 300, side='right')
    if k5 > 0 and k5 < e - a:
        pe5 = (rsv[a + k5 - 1] + 30) ** 2
        r = (rsv[a + k5:e] + 30) ** 2 / pe5 - 1
        t = tv[a + k5:e] - 300
        out['y_now'] = rule(0.30, -0.20, 120)
        out['y_tp100_sl20_30m'] = rule(1.0, -0.20, 1800)
        out['y_hold30m'] = rule(None, None, 1800)
    else:
        out['y_now'] = out['y_tp100_sl20_30m'] = out['y_hold30m'] = 0.0
    rows.append(out)
X = pd.DataFrame(rows)
R = R.merge(X, on='mid', how='left')
R.to_parquet(f'{O}/agg.parquet')
print(R.describe().T.to_string())
