"""REAL-trades view: Aiden's real live buys since 24 Nov (data-live/trades.jsonl, not dry/probe, closed, net_sol set):
what each delayed-entry variant would have given on the SAME coins and real sizes (recorded relay paths, dsim rules),
no 5-open cap (real trades were already capped). Skipped coin (gate fails) = 0 SOL. Leg 2 priced after leg 1 (stackfp impact).
-> real_<variant>.csv summary + real_daily.csv"""
import json, sys, importlib.util, numpy as np, pandas as pd
spec = importlib.util.spec_from_file_location('f1e', '/root/aiden-bot/research/f1fix/eval.py')
f1e = importlib.util.module_from_spec(spec); spec.loader.exec_module(f1e)
R = '/root/aiden-bot/research/delay'; C = f'{R}/cache'
t24 = 1795478400; assert pd.Timestamp(t24, unit='s') == pd.Timestamp('2026-11-24')
rows = []
with open('/root/aiden-bot/data-live/trades.jsonl') as fh:
    for line in fh:
        d = json.loads(line)
        if d.get('t0', 0) < t24 or d.get('dry') or d.get('probe') or d.get('net_sol') is None: continue
        if (d.get('fill') or {}).get('hypothetical'): continue
        st = d.get('stack') or {}
        rows.append(dict(id=d.get('id'), mint=d['mint'], t0=d['t0'], model=d.get('model'), size=d.get('size_sol'), net=d['net_sol'],
                         leg=st.get('leg', 1) or 1, reason=(d.get('sale') or {}).get('reason'), state=d.get('state')))
X = pd.DataFrame(rows).drop_duplicates('id', keep='last'); print(X.model.value_counts().to_dict(), X.state.value_counts().to_dict(), X.leg.value_counts().to_dict())
X = X[X.state == 'closed'].copy()
X['day'] = pd.to_datetime(X.t0, unit='s').dt.strftime('%Y-%m-%d')
TG = pd.read_parquet(f'{C}/targets.parquet').set_index('mid').mint
SIM = pd.read_parquet(f'{C}/sim.parquet'); SIM['mint'] = TG.reindex(SIM.mid).to_numpy()
VAR = ['T0'] + [f'T{T}_{g}_{tl}' for T in (5, 10, 15, 20, 30, 45) for g in ('g1', 'g2', 'g3') for tl in ('n', 'c')]
out = {'REAL': X.net.to_numpy()}
X['has'] = X.mint.isin(set(SIM.mint)); print('real closed legs', len(X), 'with path', X.has.sum())
size1 = X.groupby('mint')['size'].first()
for var in VAR:
    if var == 'T0': T, g, tl = 0, 'g3', 'n'
    else: a, g, tl = var.split('_'); T = int(a[1:])
    S = SIM[(SIM['T'] == T) & (SIM.tl == tl)].drop_duplicates('mint').set_index('mint').reindex(X.mint)
    ret = S.ret.to_numpy(); ok = np.isfinite(ret)
    if g != 'g3': ok &= S[g].fillna(False).to_numpy().astype(bool)
    r = np.where(X.leg.to_numpy() == 2,
                 f1e.impact(ret + 0.006, S.V.to_numpy(), size1.reindex(X.mint).to_numpy(), X['size'].to_numpy())[0] - 0.006, ret)
    sol = np.where(ok, X['size'].to_numpy() * (r + 0.006) - 0.0006, 0.0)
    out[var] = sol; X[var] = sol; X[var + '_buy'] = ok; X[var + '_rug'] = ok & (r < -0.4)
X['REAL'] = X.net
summ = []
for per, m in (('24Nov-2Dec', X.has), ('26Nov-1Dec', X.has & (X.day >= '2026-11-26') & (X.day <= '2026-12-01')), ('2Dec', X.has & (X.day == '2026-12-02'))):
    K = X[m].sort_values('t0')
    for var in ['REAL'] + VAR:
        b = K[var + '_buy'] if var != 'REAL' else pd.Series(True, index=K.index)
        rug = K[var + '_rug'][b].mean() * 100 if var != 'REAL' else np.nan
        summ.append(dict(per=per, var=var, sol=K[var].sum(), dd=f1e.dd(K[var].to_numpy()), legs=int(b.sum()), rug=rug))
S = pd.DataFrame(summ); S.to_csv(f'{R}/real_summary.csv', index=False)
X.to_parquet(f'{R}/real_legs.parquet')
X[X.has].groupby('day')[['REAL'] + VAR].sum().round(3).to_csv(f'{R}/real_daily.csv')
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 400)
print(S.round(3).to_string())
