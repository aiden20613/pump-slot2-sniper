"""Coin table for the window 26 Nov 12:00 -> 27 Nov 12:00 UTC: launch tables (ret etc.) + F1 scores + live trades + relay create facts.
-> scratch/rugstudy/coins.parquet"""
import json, pandas as pd, numpy as np
S = '/root/.hermes/cache/scratch/rugstudy'
T0, T1 = 1795694400, 1795780800  # 26 Nov 12:00, 27 Nov 12:00 UTC
L = pd.concat([pd.read_parquet(f'/root/aiden-bot/pipeline/launches/2026-11-{d}.parquet') for d in (26, 27)])
L = L[(L.ts >= T0) & (L.ts < T1)].drop_duplicates('mint').copy()
print('launch-table rows in window', len(L))
rows = []
for l in open(f'{S}/f1_win.jsonl'):  # f1-replay with the live 27 Nov F1 model (trained to 25 Nov), out-of-sample for 26-27 Nov
    j = json.loads(l); rows.append((j['mint'], j['score'], j['cut']))
S_ = pd.DataFrame(rows, columns=['mint', 's', 'cut']).drop_duplicates('mint')
L = L.merge(S_.rename(columns={'s': 'f1', 'cut': 'f1_cut'}), on='mint', how='left')
L['dayk'] = np.where(L.ts < 1795737600, '26', '27')
# day q90/q98 of own scores (selection only)
for k, g in L.groupby('dayk'):
    q90 = g.f1.quantile(0.90); q98 = g.f1.quantile(0.98)
    L.loc[g.index, 'q90'] = q90; L.loc[g.index, 'q98own'] = q98
L['rug'] = L.ret < -0.4
L['top10'] = L.f1 >= L.q90
L['top2'] = L.f1 >= L.f1_cut
# live trades (real), last row per id
lt = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    j = json.loads(l)
    if j.get('dry') or j.get('probe'): continue
    lt[j['id']] = j
lv = pd.DataFrame([dict(mint=j['mint'], live_ret=j.get('ret'), live_net=j.get('chain_net_sol', j.get('net_sol')), live_state=j.get('state'), live_size=j.get('size_sol')) for j in lt.values() if j.get('state') == 'closed'])
lv = lv.groupby('mint').agg(live_ret=('live_ret', 'mean'), live_net=('live_net', 'sum'), live_n=('live_ret', 'size')).reset_index()
L = L.merge(lv, on='mint', how='left')
C = pd.read_parquet(f'{S}/rx/creates_all.parquet')
L = L.merge(C[['mint', 'uri', 'user', 'sig', 'recv_us', 'slot']].rename(columns={'slot': 'cslot', 'sig': 'csig', 'user': 'cuser', 'recv_us': 'c_recv_us'}), on='mint', how='left')
print('has relay create', L.csig.notna().mean())
L.to_parquet(f'{S}/coins.parquet')
print('n', len(L), 'rugs', int(L.rug.sum()), 'rug%', round(L.rug.mean() * 100, 2))
print('f1 coverage', L.f1.notna().mean().round(3), 'by day', L.groupby('dayk').f1.apply(lambda s: s.notna().mean()).round(3).to_dict())
print('no-score rows: rug%', L[L.f1.isna()].rug.mean(), 'why', L[L.f1.isna()].why.value_counts().head(5).to_dict(), 'immediate', L[L.f1.isna()].immediate.mean())
for col in ('top10', 'top2'):
    g = L[L[col]]; print(col, len(g), 'rugs', int(g.rug.sum()), 'rug%', round(g.rug.mean() * 100, 1))
print('live closed trades in window', int(L.live_n.sum()), 'rugs', int(((L.live_ret < -0.4) * L.live_n).sum()), 'net', round(L.live_net.sum(), 3))
print('rugs by top10', L.groupby('top10').rug.sum().to_dict())
fs = (L.dev_sol.between(0.7, 1.05)) & ((L.s_buy_sol - L.dev_sol) >= 8) & (L.n_buyers01 >= 8)
print('factory-shape', int(fs.sum()), 'rug%', round(L[fs].rug.mean() * 100, 1), 'rugs in it', int(L[fs].rug.sum()))
print('ret buckets of rugs', L[L.rug].ret.describe().round(3).to_dict())
print('secs of rugs', L[L.rug].secs.describe().round(1).to_dict())
