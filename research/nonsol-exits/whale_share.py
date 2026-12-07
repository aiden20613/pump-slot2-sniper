"""How often a 'whale' (>= 15 SOL-eq single buy, after the create slot, within 180 s) hits SOL vs non-SOL launches.
This is the event the wallet-link study (research/walletlink) is built around. Paths have no user field, so the creator's own
create-slot buys are excluded by rel > 0 only. SOL-eq = amount * 30e9 / init_vqr."""
import pandas as pd, numpy as np, sys
R = '/root/aiden-bot/research/nonsol-exits'
T = pd.read_parquet(f'{R}/table.parquet', columns=['mint', 'day', 'nonsol', 'qgroup', 'established', 'init_vqr', 'ret', 'crash', 'gap', 'recreated'])
T = T[(T.gap == 0) & (T.recreated == 0)].drop_duplicates('mint')
days = sys.argv[1:] or ['2026-11-20', '2026-11-22', '2026-11-25', '2026-11-26', '2026-11-27']
out = []
for d in days:
    p = pd.read_parquet(f'{R}/paths/{d}.parquet', columns=['mint', 'rel', 'rts', 'is_buy', 'sol'])
    p = p[(p.is_buy == 1) & (p.rel > 0) & (p.rts <= 180)]
    t = T[T.day == d].set_index('mint')
    p = p[p.mint.isin(t.index)]
    p['eq'] = p.sol / 1e9  # paths.sol is already SOL-eq lamports (engine scales x*30/vq0)
    mx = p.groupby('mint').eq.max()
    t['max_buy_eq'] = mx.reindex(t.index).fillna(0)
    out.append(t.reset_index())
A = pd.concat(out)
A['grp'] = np.where(A.nonsol == 0, 'SOL', np.where(A.established == 1, 'nonSOL-est', 'nonSOL-other'))
for thr in (5, 15, 50):
    A[f'w{thr}'] = A.max_buy_eq >= thr
g = A.groupby('grp')
r = pd.DataFrame({'launches/day': g.size() / len(days), 'w5%': g.w5.mean() * 100, 'w15%': g.w15.mean() * 100, 'w50%': g.w50.mean() * 100,
                  'w15/day': g.w15.sum() / len(days)})
print('days', days); print(r.round(2).to_string())
e = A[A.grp == 'nonSOL-est']
print('\nnonSOL-est whale(>=15) launches per quote group/day:'); print((e[e.w15].groupby('qgroup').size() / len(days)).round(1).to_string())
for gname in ('SOL', 'nonSOL-est'):
    x = A[A.grp == gname]
    print(f'{gname}: slot-2 ret when whale>=15 hit {x[x.w15].ret.mean()*100:+.1f}% (n {x.w15.sum()}), else {x[~x.w15].ret.mean()*100:+.1f}%')
