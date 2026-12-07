"""After-take-profit chances by tier: real live TP trades (ret >= +25%) of V1F (tiers) and fp (flat; split by score margin),
what the coin did after our sell (pump-feed recordings), and simple 'hold longer' rules on the tier-2 trades."""
import glob, numpy as np, pandas as pd
W = '/root/.hermes/cache/scratch/tpall'
D = pd.read_parquet(f'{W}/trades.parquet')
E = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{W}/ev/*.parquet')]).sort_values(['mid', 'slot', 'seq']); E['px'] = E.vsr / E.vtr
mids = pd.read_parquet(f'{W}/targets.parquet').set_index('mint').mid.to_dict()
G = {m: g for m, g in E.groupby('mid')}
R = []
for _, a in D.iterrows():
    g = G.get(mids[a.mint])
    if g is None: continue
    ts = g.ets.to_numpy(); px = g.px.to_numpy(); sol = g.vsr.to_numpy() / 1e9; cl = a.closed
    if not (ts <= cl).any(): continue
    pout = px[ts <= cl][-1]
    gi = np.flatnonzero((sol >= 113) & (ts > cl))
    def mx(s):
        m = (ts > cl) & (ts <= cl + s); return px[m].max() / pout if m.any() else 1.0
    hold = {}
    for N in (2, 5, 10):
        end = cl + 60 * N
        f = px[gi[0]] / pout if len(gi) and ts[gi[0]] <= end else px[ts <= end][-1] / pout
        hold[N] = a['size'] * ((1 + a.ret) * f - 1) - a['size'] * a.ret
    R.append(dict(bot=a.bot, mult=a.mult, ret=a.ret, size=a['size'], margin=(a.score - a.cut) if a.score is not None and a.cut is not None else np.nan,
                  grad=bool(len(gi)), m5=mx(300), m30=mx(1800), h2=hold[2], h5=hold[5], h10=hold[10]))
X = pd.DataFrame(R)
X.loc[X.bot == 'fp', 'mult'] = pd.qcut(X.loc[X.bot == 'fp', 'margin'], 3, labels=['low', 'mid', 'high']).astype(str)
def line(lab, x):
    print(f'{lab:28s} n {len(x):3d} | graduated after sell {x.grad.mean()*100:3.0f}% | +30% more (30m) {np.mean(x.m30 >= 1.3)*100:3.0f}% '
          f'| +100% more {np.mean(x.m30 >= 2)*100:3.0f}% | median peak {x.m30.median():.2f}x | hold-2m {x.h2.sum():+.3f} 5m {x.h5.sum():+.3f} 10m {x.h10.sum():+.3f} SOL')
print('REAL TP trades 30 Nov -> 4 Dec (ret >= +25%), what happened after our sell:')
for m in (0.5, 1.0, 2.0):
    line(f'V1F tier {m}x', X[(X.bot == 'V1F') & (X.mult == m)])
for m in ('low', 'mid', 'high'):
    line(f'fp score {m}', X[(X.bot == 'fp') & (X.mult == m)])
print()
for lab, x in (('V1F 2x, TP +25..100%', X[(X.bot == 'V1F') & (X.mult == 2) & (X.ret < 1)]), ('V1F 2x, TP >= +100%', X[(X.bot == 'V1F') & (X.mult == 2) & (X.ret >= 1)]),
               ('V1F 1x, TP >= +100%', X[(X.bot == 'V1F') & (X.mult == 1) & (X.ret >= 1)])):
    line(lab, x)
X.to_parquet(f'{W}/after_tp.parquet')
