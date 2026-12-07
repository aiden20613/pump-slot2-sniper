"""Gate: own sim at slot 2 (T0) vs stored ret (meta) for all target picks."""
import numpy as np, pandas as pd
C = '/root/aiden-bot/research/delay/cache'
TG = pd.read_parquet(f'{C}/targets.parquet')
S = pd.read_parquet(f'{C}/sim.parquet'); S = S[S['T'] == 0].merge(TG[['mid', 'mint', 'src']], on='mid')
M = pd.read_parquet('/root/aiden-bot/research/f1fix/cache/meta.parquet', columns=['mint', 'day', 'ret', 'secs']).drop_duplicates('mint')
J = TG[TG.src == 'pick'].merge(M, on='mint', how='left').merge(S[['mint', 'ret', 'hold', 'why']].rename(columns={'ret': 'sret'}), on='mint', how='left')
J = J[np.isfinite(J.ret)]
d = (J.sret - J.ret).abs()
print('picks with stored ret', len(J), 'no path', J.sret.isna().sum())
for tol in (1e-6, 1e-3, 1e-2):
    print(f'|sim-stored| <= {tol}: {100 * (d <= tol).mean():.2f}%')
print('mean stored', J.ret.mean(), 'mean sim', J.sret.mean(), 'hold vs secs exact', 100 * (J.hold == J.secs.fillna(120)).mean())
B = J[d > 1e-3]; print(B.groupby('day').size().sort_values().tail(8).to_dict())
print('mean diff on mismatches', (B.sret - B.ret).mean(), 'n', len(B))
