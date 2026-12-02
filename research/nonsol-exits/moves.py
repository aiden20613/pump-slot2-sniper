"""How far coins move after our entry (end of slot 2), SOL vs non-SOL: share reaching +X% / falling -Y% within 2 and 5 min,
and share reaching +X% BEFORE a -20% drop. Price-based (curve price vs entry price, no fees), from the engine's paths."""
import sys, glob, numpy as np, pandas as pd
R = '/root/aiden-bot/research/nonsol-exits'
days = sys.argv[1:] or ['2026-11-25', '2026-11-26', '2026-11-27', '2026-11-28', '2026-11-29']
T = pd.read_parquet(f'{R}/table.parquet', columns=['mint', 'nonsol', 'qgroup', 'established', 'gap', 'recreated', 'day'])
T = T[T.day.isin(days) & ~T.recreated.astype(bool) & ~T.gap.fillna(False).astype(bool)].drop_duplicates('mint').set_index('mint')
UP = [1.1, 1.2, 1.3, 1.5, 2.0, 3.0]; DN = [0.9, 0.8, 0.6, 0.4]
rows = []
for d in days:
    P = pd.read_parquet(f'{R}/paths/{d}.parquet', columns=['mint', 'rel', 'rts', 'vsr', 'vtr', 'late'])
    P = P[P.mint.isin(T.index)]
    for m, g in P.groupby('mint', sort=False):
        rel = g.rel.to_numpy(); rts = g.rts.to_numpy(); px = g.vsr.to_numpy() / g.vtr.to_numpy()
        e = np.nonzero(rel <= 2)[0]
        p0 = px[e[-1]] if len(e) else 30e9 / 1.073e15; st = e[-1] + 1 if len(e) else 0
        r = dict(mint=m)
        for H in (120, 300):
            w = px[st:][rts[st:] <= H] / p0
            r[f'max{H}'] = w.max() if len(w) else 1.0; r[f'min{H}'] = w.min() if len(w) else 1.0
            if H == 120:
                for u in UP:   # reach +u before a -20% drop
                    hu = np.nonzero(w >= u)[0]; hd = np.nonzero(w <= 0.8)[0]
                    r[f'first{u}'] = len(hu) > 0 and (len(hd) == 0 or hu[0] < hd[0])
        rows.append(r)
    print(d, len(rows), flush=True)
X = pd.DataFrame(rows).set_index('mint').join(T)
X = pd.concat([X, T[~T.index.isin(X.index)]])            # launches with no trade after entry: never moved
for c in X.columns:
    if c.startswith(('max', 'min')): X[c] = X[c].fillna(1.0)
    if c.startswith('first'): X[c] = X[c].fillna(False).astype(bool)
X['grp'] = np.where(~X.nonsol.astype(bool), 'SOL', np.where(X.established.astype(bool), 'non-SOL est.', 'non-SOL tail'))
def tab(G):
    o = {'coins': len(G)}
    for u in UP: o[f'reach +{round((u-1)*100)}% 2m'] = (G.max120 >= u).mean() * 100
    for u in UP: o[f'reach +{round((u-1)*100)}% 5m'] = (G.max300 >= u).mean() * 100
    for u in UP: o[f'+{round((u-1)*100)}% before -20%'] = G[f'first{u}'].mean() * 100
    for dn in DN: o[f'drop -{round((1-dn)*100)}% 2m'] = (G.min120 <= dn).mean() * 100
    return pd.Series(o)
pd.set_option('display.width', 220)
out = pd.concat({'SOL': tab(X[X.grp == 'SOL']), 'non-SOL all': tab(X[X.grp != 'SOL']), 'non-SOL est.': tab(X[X.grp == 'non-SOL est.'])}, axis=1)
print(f'\nDAYS {days[0]}..{days[-1]}  (price vs entry at end of slot 2, no fees)'); print(out.round(2).to_string())
Q = X[X.grp != 'SOL'].groupby('qgroup').apply(tab).T.round(1)
print(Q.to_string())
X.to_parquet(f'{R}/moves.parquet')
