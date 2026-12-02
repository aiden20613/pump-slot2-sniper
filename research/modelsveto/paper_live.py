"""Paper-live check: the paper bot's real trades (data/trades.jsonl, read-only) per model, with and without vetoing coins
whose P(rug) >= 0.3 (rug model 'full', 4 seeds; each seed's veto applied separately, then averaged).
Window: first paper trade on/after 2026-11-19 00:00 UTC .. 2026-11-26 23:59 UTC (P(rug) exists through the 26 Nov export).
P&L: flat 0.05 = 0.05*(ret+0.006)-0.0006 (same convention as the backtest; paper ret is at 0.1 SOL) and the bot's real
net_sol at its 0.1 SOL size. Tiers: margin = score - cutoff (the bot's own) with that model's TUNE edges from eval.py.
"""
import json, glob
import numpy as np, pandas as pd
O = '/root/.hermes/cache/scratch/modelsveto'; H = '/root/aiden-bot/research/modelsveto'
T0 = pd.Timestamp('2026-11-19', tz='UTC').timestamp(); T1 = pd.Timestamp('2026-11-27', tz='UTC').timestamp()
rows = [json.loads(l) for l in open('/root/aiden-bot/data/trades.jsonl')]
T = pd.DataFrame(rows)
print('models in trades.jsonl', T.model.value_counts().to_dict(), 'ts', pd.to_datetime(T.ts.min(), unit='s'), pd.to_datetime(T.ts.max(), unit='s'))
T = T[(T.ts >= T0) & (T.ts < T1) & T.ret.notna()].copy()
T['day'] = pd.to_datetime(T.ts, unit='s').dt.strftime('%Y-%m-%d')
nP = sum(1 for _ in open('/root/aiden-bot/data/paused.jsonl'))
PR = {s: pd.read_parquet(f'{O}/preds/full_s{s}.parquet', columns=['mint', 'p', 'f1cand']) for s in (1, 2, 3, 4)}
PK = pd.read_parquet(f'{O}/picks.parquet', columns=['model', 'margin'])
EDG = {m: np.quantile(g.margin, [0.2, 0.4, 0.6, 0.8]) for m, g in pd.read_parquet(f'{O}/picks.parquet').query("day <= '2026-11-16'").groupby('model')}
MULT = np.array([0.5, 1, 1, 1, 2])
def dd_of(sol):
    c = np.cumsum(sol); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
out = []
days = sorted(T.day.unique()); nd = len(days)
for m, g in T.sort_values('ts').groupby('model'):
    ret = g.ret.to_numpy()
    sizes = {'flat': np.full(len(g), 0.05)}
    if m in EDG: sizes['tiers'] = 0.0425 * MULT[np.searchsorted(EDG[m], (g.score - g.cutoff).to_numpy(), 'left')]
    for sz, size in sizes.items():
        sol = size * (ret + 0.006) - 0.0006
        r = dict(model=m, sizing=sz, days=nd, trades=len(g), first=g.day.min(), sol_day=sol.sum() / nd, dd=dd_of(sol),
                 rug_share=(ret < -0.4).mean(), real_net_sol_0p1=g.net_sol.sum())
        V = []
        for s, P in PR.items():
            p = g[['mint']].merge(P, on='mint', how='left').p.to_numpy()
            cov = np.isfinite(p).mean(); v = np.nan_to_num(p, nan=-1) >= 0.3
            V.append(dict(cov=cov, v_day=v.sum() / nd, v_net=sol[v].sum() / nd, v_rug=(ret[v] < -0.4).mean() if v.any() else np.nan,
                          sol_v=sol[~v].sum() / nd, dd_v=dd_of(sol[~v]), rug_v=(ret[~v] < -0.4).mean(),
                          real_v=g.net_sol.to_numpy()[~v].sum(), ood=(~(g[['mint']].merge(P, on='mint', how='left').f1cand == True)).mean()))
        V = pd.DataFrame(V)
        r.update(pcov=V['cov'].mean(), veto_sol_day=V.sol_v.mean(), veto_dd=V.dd_v.mean(), veto_dd_worst=V.dd_v.min(),
                 vetoed_day=V.v_day.mean(), vetoed_net_day=V.v_net.mean(), vetoed_rug=V.v_rug.mean(), veto_rug_share=V.rug_v.mean(),
                 veto_real_net_sol_0p1=V.real_v.mean(), ood=V.ood.mean())
        out.append(r)
R = pd.DataFrame(out); R.to_csv(f'{O}/paper_live.csv', index=False); R.to_csv(f'{H}/paper_live.csv', index=False)
pd.set_option('display.width', 250)
print(f'window {days[0]}..{days[-1]} ({nd} days); paused.jsonl rows (not traded, not counted): {nP}')
print(R.round(3).to_string(index=False))
