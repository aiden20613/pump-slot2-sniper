"""Every model with / without the rug-model veto (P(rug) >= 0.3), flat 0.05 and score tiers, 4 seeds.

Picks: score >= cut (yesterday's q98; ens: q99 of all launches, non-busy -1e9) from walk-forward daily retrain
  (scratch/modelsveto/scores; F1 from rugwave/scores + rugmodel/scores).
Sizing: flat 0.05; tiers 0.0425 x [0.5,1,1,1,2][searchsorted(EDGES, s - cut, 'left')], EDGES = that model's margin
  quintiles over its TUNE (30 Oct-16 Nov) picks pooled over seeds (F1: live edges).
P&L per buy = size*(ret+0.006) - 0.0006. Veto: skip if P(rug, rug-model seed k) >= 0.3 (from 2 Nov; seed k <-> model seed k).
Periods TUNE 2-16 Nov, TEST 17-26 Nov. DD from 0 on each period's own path (ts order).
Writes scratch/modelsveto/{runs.csv, table.csv, cum_hourly.parquet, picks.parquet}
"""
import glob, os
import numpy as np, pandas as pd
O = '/root/.hermes/cache/scratch/modelsveto'; S = '/root/.hermes/cache/scratch/rugmodel'; RW = '/root/aiden-bot/research/rugwave'
H = '/root/aiden-bot/research/modelsveto'
MODELS = ['base', 'template', 'shape', 'copy', 'ens', 'fp', 'F1']
SEEDS = [1, 2, 3, 4]
DAYS = [d.strftime('%Y-%m-%d') for d in pd.date_range('2026-10-30', '2026-11-26')]
PER = {'TUNE': ('2026-11-02', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-26')}
F1EDGES = np.array([0.0065, 0.0155, 0.0292, 0.0549]); MULT = np.array([0.5, 1, 1, 1, 2]); BASE = 0.0425; FLAT = 0.05
TH = float(os.environ.get('TH', '0.3'))

L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'ret', 'gap']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
               if '2026-10-30' <= f[-18:-8] <= '2026-11-26'], ignore_index=True)
L['order'] = np.arange(len(L)); L = L.drop_duplicates('mint', keep='first')
PR = {s: pd.read_parquet(f'{O}/preds/full_s{s}.parquet', columns=['mint', 'p', 'f1cand']) for s in SEEDS}

def load(model, seed):
    if model == 'F1':
        fs = [f for d in DAYS for f in (f'{S}/scores/F1_s{seed}_{d}.parquet', f'{RW}/scores/F1_s{seed}_{d}.parquet') if os.path.exists(f)]
        A = pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates('mint', keep='first')   # rugmodel/scores first (26 Nov)
    else:
        fs = [f'{O}/scores/{model}_s{seed}_{d}.parquet' for d in DAYS]
        if not all(os.path.exists(f) for f in fs): return None
        A = pd.concat([pd.read_parquet(f) for f in fs])
    if A.day.nunique() != len(DAYS): return None
    P = A[A.s >= A.cut][['mint', 'day', 's', 'cut']].merge(L, on='mint', how='left', validate='1:1')
    P = P.merge(PR[seed], on='mint', how='left').sort_values(['ts', 'order']).reset_index(drop=True)
    P['margin'] = P.s - P.cut; P['model'] = model; P['seed'] = seed
    return P

PK = {}
for m in MODELS:
    for s in SEEDS:
        P = load(m, s)
        if P is not None: PK[(m, s)] = P
print('loaded', sorted(set(k[0] for k in PK)), {m: sorted(k[1] for k in PK if k[0] == m) for m in MODELS}, flush=True)
EDGES = {}
for m in MODELS:
    ss = [PK[(m, s)] for s in SEEDS if (m, s) in PK]
    if not ss: continue
    if m == 'F1': EDGES[m] = F1EDGES; continue
    t = pd.concat(ss); t = t[t.day <= '2026-11-16']
    EDGES[m] = np.quantile(t.margin, [0.2, 0.4, 0.6, 0.8])
print('tier edges', {k: np.round(v, 4).tolist() for k, v in EDGES.items()}, flush=True)

def dd_of(sol):
    c = np.cumsum(sol)
    return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0

rows, cum, keep_picks = [], {}, []
for (m, s), P in PK.items():
    ret = P.ret.to_numpy(); mult = MULT[np.searchsorted(EDGES[m], P.margin.to_numpy(), 'left')]
    pr = P.p.to_numpy(); hasp = (P.day >= '2026-11-02').to_numpy()
    assert np.isfinite(pr[hasp]).all(), (m, s, 'missing P(rug)')
    veto = hasp & (np.nan_to_num(pr, nan=-1) >= TH)
    ood = hasp & ~(P.f1cand.to_numpy(object) == True)
    for sz, size in (('flat', np.full(len(P), FLAT)), ('tiers', BASE * mult)):
        sol = size * (ret + 0.006) - 0.0006
        for vt in ('no veto', 'veto'):
            keep = ~veto if vt == 'veto' else np.ones(len(P), bool)
            for per, (a, b) in PER.items():
                pm = ((P.day >= a) & (P.day <= b)).to_numpy(); pdays = [d for d in DAYS if a <= d <= b]
                k = pm & keep; r = pm & veto
                dsum = pd.Series(sol[k]).groupby(P.day.values[k]).sum().reindex(pdays).fillna(0)
                rows.append(dict(model=m, seed=s, sizing=sz, veto=vt, period=per, sol_day=sol[k].sum() / len(pdays), dd=dd_of(sol[k]),
                                 worst_day=float(dsum.min()), pos_days=int((dsum > 0).sum()), buys_day=k.sum() / len(pdays),
                                 rug_share=float((ret[k] < -0.4).mean()), pct_buy=float(ret[k].mean() + 0.006) * 100,
                                 vetoed_day=r.sum() / len(pdays), vetoed_net_day=sol[r].sum() / len(pdays),
                                 vetoed_rug_share=float((ret[r] < -0.4).mean()) if r.any() else np.nan,
                                 ood_share=float(ood[pm].mean()), ood_share_vetoed=float(ood[r].mean()) if r.any() else np.nan))
            if s in SEEDS:
                cum[(m, sz, vt, s)] = pd.Series(np.where(keep, sol, 0.0), index=P.ts.values)
    keep_picks.append(P.assign(mult=mult, veto=veto, ood=ood)[['model', 'seed', 'mint', 'ts', 'day', 's', 'cut', 'margin', 'mult', 'ret',
                                                               'p', 'f1cand', 'veto', 'ood']])
G = pd.DataFrame(rows); G.to_csv(f'{O}/runs.csv', index=False)
pd.concat(keep_picks).to_parquet(f'{O}/picks.parquet')
A = G.groupby(['model', 'sizing', 'veto', 'period']).agg(
    seeds=('seed', 'nunique'), sol_day=('sol_day', 'mean'), dd=('dd', 'mean'), dd_worst=('dd', 'min'), worst_day=('worst_day', 'mean'),
    buys_day=('buys_day', 'mean'), pct_buy=('pct_buy', 'mean'), rug_share=('rug_share', 'mean'), vetoed_day=('vetoed_day', 'mean'),
    vetoed_net_day=('vetoed_net_day', 'mean'), vetoed_rug=('vetoed_rug_share', 'mean'), ood=('ood_share', 'mean'),
    ood_vetoed=('ood_share_vetoed', 'mean')).reset_index()
# seeds where the veto cut DD
w = G.pivot_table(index=['model', 'sizing', 'seed', 'period'], columns='veto', values='dd').reset_index()
w['better'] = w['veto'] > w['no veto'] + 1e-12
A = A.merge(w.groupby(['model', 'sizing', 'period']).better.sum().rename('dd_better_seeds').reset_index(), on=['model', 'sizing', 'period'])
A.to_csv(f'{O}/table.csv', index=False); A.to_csv(f'{H}/table.csv', index=False)
t0 = min(c.index.min() for c in cum.values()); t1 = max(c.index.max() for c in cum.values())
hrs = np.arange((t0 // 3600) * 3600, (t1 // 3600 + 2) * 3600, 3600)
CU = {}
for key in sorted(set(k[:3] for k in cum)):
    CU['|'.join(key)] = np.mean([cum[key + (s,)].groupby((cum[key + (s,)].index // 3600) * 3600).sum().reindex(hrs).fillna(0).cumsum().values
                                 for s in SEEDS if key + (s,) in cum], axis=0)
pd.DataFrame(CU, index=hrs).to_parquet(f'{O}/cum_hourly.parquet')
pd.set_option('display.width', 250)
for sz in ('tiers', 'flat'):
    T = A[A.sizing == sz]
    print(f'\n=== {sz} ===')
    print(T.drop(columns='sizing').round(3).to_string(index=False))
