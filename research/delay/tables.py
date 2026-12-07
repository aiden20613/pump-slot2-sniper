"""Per-day table + why-table (mechanism) for the delay study."""
import numpy as np, pandas as pd
R = '/root/aiden-bot/research/delay'; C = f'{R}/cache'
pd.set_option('display.width', 250)
D = pd.read_csv(f'{R}/daily_all.csv')
SEL = ['STORED', 'T5_g2_n', 'T10_g2_n', 'T30_g2_n', 'T45_g2_n', 'T45_g1_n', 'T10_g3_n']
for m in ('V1F', 'V0'):
    K = D[(D.model == m) & D['var'].isin(SEL)].groupby(['day', 'var']).sol.mean().unstack()[SEL]
    print(f'== per day SOL ({m}, mean of 4 seeds; 2 Dec = 00:00-12:57 UTC only)'); print(K.round(2).to_string())
    print(K.sum().round(2).to_string())
# mechanism: V1F seed 1 picks, flat, leg 1, before the cap
L = pd.read_parquet(f'{R}/legs_all.parquet', columns=['model', 'seed', 'var', 'mint', 'day', 'ret', 'leg', 'why'])
TG = pd.read_parquet(f'{C}/targets.parquet').set_index('mid').mint
S = pd.read_parquet(f'{C}/sim.parquet'); S['mint'] = TG.reindex(S.mid).to_numpy()
P = L[(L.model == 'V1F') & (L.seed == 1) & (L['var'] == 'STORED') & (L.leg == 1)][['mint', 'day', 'ret']].rename(columns={'ret': 'r2'})
base = S[(S['T'] == 0)].drop_duplicates('mint').set_index('mint')
P['r0'] = base.ret.reindex(P.mint).to_numpy(); P['w0'] = base.why.reindex(P.mint).to_numpy()
rows = []
for T in (5, 10, 20, 45):
    X = S[(S['T'] == T) & (S.tl == 'n')].drop_duplicates('mint').set_index('mint').reindex(P.mint)
    for g in ('g1', 'g2', 'g3'):
        ok = np.ones(len(P), bool) if g == 'g3' else X[g].fillna(False).to_numpy().astype(bool)
        ok &= np.isfinite(X.ret.to_numpy())
        r0 = P.r0.to_numpy(); rT = X.ret.to_numpy(); rug0 = r0 < -0.4
        rows.append(dict(T=T, gate=g, kept=100 * ok.mean(), slot2_kept=100 * np.nanmean(r0[ok]), slot2_skipped=100 * np.nanmean(r0[~ok]) if (~ok).any() else np.nan,
                         delayed_kept=100 * np.nanmean(rT[ok]), rugs_skipped=100 * (~ok & rug0).sum() / rug0.sum(),
                         tp_slot2_skipped=100 * (~ok & (P.w0.to_numpy() == 0)).sum() / (P.w0.to_numpy() == 0).sum(),
                         entry_vs_slot2=np.nanmedian(X.pr.to_numpy()[ok]), rug_delayed=100 * np.nanmean(rT[ok] < -0.4)))
W = pd.DataFrame(rows); W.to_csv(f'{R}/why.csv', index=False)
print('== why (V1F seed 1, all picks 30 Oct-2 Dec, avg ret % per pick at 0.1 SOL flat, before cap)'); print(W.round(1).to_string())
