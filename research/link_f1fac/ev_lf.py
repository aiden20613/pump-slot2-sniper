"""link_f1fac trading evaluation (SIMULATED walk-forward).
Rule (F1 and V1F live rule, = link_all/ev.py V1F): buy if score >= q98 of yesterday's scores (LAST of each day-D model);
size 0.0425 x [.5,1,1,1,2] by margin s-cut (edges 0.0065/0.0155/0.0292/0.0549); max 5 open (slot freed ts+0.5+secs);
P&L = size*(ret+0.006)-0.0006 (+30/-20/120 s at slot 2, stored ret); no crash pause.
FACTORY VETO: skip the buy when detector P >= thr (P of the same seed; launches without a P are not vetoed), applied before the cap.
Models: F1 (link_f1fac F_F1 = rugwave F1 rebuilt exactly), F1L (+19 lk_*), F1LL (+lite 4); V1F = facgate ALL_s<k> (<= 3 Dec) +
link_all V_BASE (4-6 Dec) stored scores (no retraining). Detectors: OLD / LK / LT / LX from det_lf.py.
env SEEDS=1 FROM TO SUF DETS=OLD,LK,LX,LT -> runs_<SUF>.csv daily_<SUF>.csv picks_<SUF>.parquet"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/traps')
from common import cap_keep, dd, MULT, LIVE, BASE as BSIZE  # noqa: E402
R = '/root/aiden-bot/research'; P = f'{R}/link_f1fac'; C = f'{P}/cache'; SC = '/root/.hermes/cache/scratch/link_f1fac/F'
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]; SUF = os.environ.get('SUF', 's1')
DETS = os.environ.get('DETS', 'OLD,LK,LX,LT').split(',')
DAYS = pd.date_range('2026-10-30', '2026-12-06').strftime('%Y-%m-%d').tolist()
D0 = [d for d in DAYS if os.environ.get('FROM', '2026-10-30') <= d <= os.environ.get('TO', '2026-12-06')]
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'),
       'D2_6': ('2026-12-02', '2026-12-06')}
def per_of(d):
    for p, (a, b) in PER.items():
        if a <= d <= b: return p
MV = pd.read_parquet(f'{SC}/MV_v1f.parquet').set_index('mint')

def model_scores(m, k):
    out = []
    for d in D0:
        if m == 'V1F':
            f = f'{R}/facgate/cache/scores/ALL_s{k}_{d}.parquet' if d <= '2026-12-03' else f'{R}/link_all/cache/scores/V_BASE_s{k}_{d}.parquet'
        else: f = f'{C}/scores/F_{m}_s{k}_{d}.parquet'
        if not os.path.exists(f): return None
        a = pd.read_parquet(f)
        cut = float(np.quantile(a[a.which == 'L'].s, 0.98)); out.append(a[a.which == 'D'][['mint', 's']].assign(tday=d, cut=cut))
    return pd.concat(out, ignore_index=True)

def det_p(v, k):
    fs = [f'{C}/det/{v}_s{k}_{d}.parquet' for d in D0]
    if not all(os.path.exists(f) for f in fs): return None
    return pd.concat([pd.read_parquet(f, columns=['mint', 'p']) for f in fs]).drop_duplicates('mint').set_index('mint').p

def sim(S, p=None, thr=None):
    Y = S[S.s >= S.cut].join(MV[['ts', 'ret', 'secs']], on='mint')
    Y = Y[np.isfinite(Y.ret)].copy(); Y['secs'] = Y.secs.fillna(120)
    Y['p'] = np.nan if p is None else p.reindex(Y.mint).to_numpy()
    if thr is not None: Y = Y[~(Y.p >= thr)]
    Y['tier'] = np.searchsorted(LIVE, (Y.s - Y.cut).to_numpy(), 'left')
    Y = Y.sort_values('ts', kind='stable').reset_index(drop=True)
    Y['size'] = BSIZE * MULT[Y.tier.to_numpy()]
    Y = Y[cap_keep(Y.ts.to_numpy(float), Y.secs.to_numpy(float))].copy()
    Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006
    return Y

def main():
    runs, daily, picks = [], [], []
    for k in SEEDS:
        PS = {v: det_p(v, k) for v in DETS}
        for m in os.environ.get('MODELS', 'F1,F1L,F1LL,V1F').split(','):
            S = model_scores(m, k)
            if S is None: print(f'{m} s{k}: incomplete, skipped'); continue
            combos = [(None, None)] + ([(v, t) for v in DETS for t in (0.2, 0.3) if PS[v] is not None] if m in ('F1', 'V1F') else [])
            for v, t in combos:
                Y = sim(S, PS.get(v) if v else None, t)
                name = m + ('' if v is None else f'|{v}{t}')
                Y['per'] = Y.tday.map(per_of)
                picks.append(Y[['mint', 'tday', 'per', 'ts', 's', 'cut', 'ret', 'size', 'sol', 'p']].assign(var=name, seed=k))
                ds = Y.groupby('tday').sol.sum().reindex(D0, fill_value=0.0)
                for d in D0: daily.append(dict(var=name, seed=k, day=d, per=per_of(d), sol=ds[d], buys=int((Y.tday == d).sum())))
                for per in list(PER) + ['TT']:
                    dsel = [d for d in D0 if (per_of(d) in ('TUNE', 'TEST') if per == 'TT' else per_of(d) == per)]
                    if not dsel: continue
                    b = Y[Y.tday.isin(dsel)]
                    runs.append(dict(var=name, model=m, det=v or 'off', thr=t, seed=k, per=per, days=len(dsel), sol=b.sol.sum(),
                                     sol_day=b.sol.sum() / len(dsel), dd=dd(b.sol.to_numpy()), buys_day=len(b) / len(dsel),
                                     rug=100 * (b.ret < -0.4).mean() if len(b) else np.nan, worst_day=ds.reindex(dsel).min()))
    pd.DataFrame(runs).to_csv(f'{P}/runs_{SUF}.csv', index=False); pd.DataFrame(daily).to_csv(f'{P}/daily_{SUF}.csv', index=False)
    pd.concat(picks, ignore_index=True).to_parquet(f'{P}/picks_{SUF}.parquet')
    print(f'wrote {SUF}: {len(runs)} run rows')

if __name__ == '__main__':
    main()
