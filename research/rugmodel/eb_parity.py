"""Parity: decoded slot 0-1 buyers (ebx.py) vs pf/early_buyers.parquet on 2026-11-18."""
import glob, pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/rugmodel'
E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{S}/eb/2026-11-1[89]_*.parquet'))])
L = pd.read_parquet('/root/aiden-bot/pipeline/launches/2026-11-18.parquet', columns=['mint', 'creator', 'n_buyers01', 'dev_sol', 's_buy_sol'])
E = E.drop_duplicates(['sig', 'mint', 'user', 'sol', 'is_buy'])
E = E[E.mint.isin(L.mint)].merge(L[['mint', 'creator']], on='mint')
B = E[(E.is_buy == 1) & (E.user != E.creator)].groupby(['mint', 'user']).sol.sum().reset_index()
P = pd.read_parquet('/root/.hermes/cache/scratch/pf/early_buyers.parquet', filters=[('day', '=', '2026-11-18')])
print('decoded pairs', len(B), 'pf pairs', len(P), 'pf at_decision', P.at_decision.sum())
m = B.merge(P[['mint', 'wallet', 'sol', 'at_decision']].rename(columns={'wallet': 'user'}), on=['mint', 'user'], how='outer', indicator=True)
print(m._merge.value_counts())
both = m[m._merge == 'both']; print('sol close', np.isclose(both.sol_x, both.sol_y, rtol=1e-6).mean())
# vs launch table n_buyers01 (at decision)
nb = B.groupby('mint').size().reindex(L.mint).fillna(0)
print('n buyers equal n_buyers01:', (nb.values == L.n_buyers01.fillna(0).values).mean())
cs = E[(E.is_buy == 1) & (E.user == E.creator)].groupby('mint').sol.sum().reindex(L.mint).fillna(0)
print('creator buy ~ dev_sol (1e-3):', np.isclose(cs.values, L.dev_sol.fillna(0).values, atol=1e-3).mean())
