import numpy as np, pandas as pd, json
N = pd.read_parquet('cache/nc.parquet'); print('min p50/p20', N[[c for c in N.columns if c.endswith(('p50', 'p20'))]].min().min())
T = pd.read_parquet('/root/aiden-bot/research/hotfix/ext/pl/launches/2026-12-02.parquet', columns=['mint', 'ts', 'name', 'ret', 's_rsr_sol', 'cp_n_1h'])
S = T[T.name.str.contains('tiktok', case=False, na=False) & (T.s_rsr_sol >= 4)].merge(N, on='mint').sort_values('ts')
S['t'] = pd.to_datetime(S.ts, unit='s').dt.strftime('%H:%M:%S')
print(S[['t', 'name', 'ret', 'cp_n_1h', 'nc_nm_n1h', 'nc_nm_n24h', 'nc_nm_p20', 'nc_nm_p50', 'nc_nm_t20min', 'nc_nm_t20med', 'nc_nm_lpeak', 'nc_nm_lret', 'nc_cr_n24h']].tail(12).to_string())
