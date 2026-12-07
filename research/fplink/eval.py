"""fplink eval = paper1/eval.py rule: flat 0.05 SOL, P&L/buy = 0.05*(ret+0.006)-0.0006, buy if s >= cut (yesterday's q98),
max 5 open (open from ts to ts+1+secs), crash pause (skip while crash30 >= 0.054 with >= 20 revealed; = live fp rule).
pause=0 rows are kept as a reference.
usage: SEEDS=1,2,3,4 VARS=FP,FPL,FPLL SUF=final python eval.py -> runs_<SUF>.csv, daily_<SUF>.csv, picks_<SUF>.parquet"""
import os, glob
import numpy as np, pandas as pd
P = '/root/aiden-bot/research/fplink'
SEEDS = [int(x) for x in os.environ.get('SEEDS', '1').split(',')]
VARS = os.environ.get('VARS', 'FP,FPL').split(',')
SUF = os.environ.get('SUF', 's1')
THETA = 0.054; SIZE, CAP = 0.05, 5
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'),
       'DEC2_6': ('2026-12-02', '2026-12-06')}
EXTRA = {'TT': ['TUNE', 'TEST'], 'S1': None}  # S1 = 29 Nov - 6 Dec (stage-1 window)
def period(d):
    for k, (a, b) in PER.items():
        if a <= d <= b: return k
    return None
def maxdd(x):
    c = np.concatenate([[0.0], np.cumsum(x)]); return float((c - np.maximum.accumulate(c)).min())
def main():
    meta = pd.read_parquet(f'{P}/cache/meta.parquet', columns=['mint', 'ts', 'ret', 'secs', 'crash30', 'wx_n']).set_index('mint')
    fac = pd.read_parquet(f'{P}/cache/fac.parquet').set_index('mint') if os.path.exists(f'{P}/cache/fac.parquet') else None
    runs, daily, picks = [], [], []
    for v in VARS:
        for k in SEEDS:
            fs = sorted(glob.glob(f'{P}/cache/scores/{v}_s{k}_*.parquet'))
            if not fs: continue
            Sx = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
            days_avail = sorted(set(Sx.day))
            Sx = Sx[Sx.s >= Sx.cut].join(meta, on='mint', how='inner')
            Sx = Sx[Sx.ret.notna()].sort_values('ts')
            if fac is not None: Sx = Sx.join(fac[['broad']], on='mint')
            else: Sx['broad'] = np.nan
            for pause in (1, 0):
                T = Sx[~((Sx.crash30 >= THETA) & (Sx.wx_n >= 20))] if pause else Sx
                ts = T.ts.to_numpy(); ends = (T.ts + 1 + T.secs.fillna(120)).to_numpy()
                keep = np.zeros(len(T), bool); open_ = []
                for i in range(len(T)):
                    open_ = [e for e in open_ if e > ts[i]]
                    if len(open_) < CAP: keep[i] = True; open_.append(ends[i])
                B = T[keep].copy()
                B['pnl'] = SIZE * (B.ret + 0.006) - 0.0006; B['per'] = B.day.map(period)
                B['model'] = v; B['seed'] = k; B['pause'] = pause
                picks.append(B[['model', 'seed', 'pause', 'mint', 'day', 'per', 'ts', 's', 'cut', 'ret', 'pnl', 'broad']])
                dd = B.groupby('day').pnl.sum().reindex(days_avail, fill_value=0.0)
                for d, x in dd.items():
                    daily.append(dict(model=v, seed=k, pause=pause, day=d, per=period(d), sol=x, buys=int((B.day == d).sum())))
                groups = {**{p: [d for d in days_avail if period(d) == p] for p in PER},
                          'TT': [d for d in days_avail if period(d) in ('TUNE', 'TEST')],
                          'S1': [d for d in days_avail if '2026-11-29' <= d <= '2026-12-06']}
                for g, dsel in groups.items():
                    if not dsel: continue
                    b = B[B.day.isin(dsel)]
                    runs.append(dict(model=v, seed=k, pause=pause, per=g, days=len(dsel), sol=b.pnl.sum(),
                                     sol_day=b.pnl.sum() / len(dsel), dd=maxdd(b.pnl.to_numpy()), buys_day=len(b) / len(dsel),
                                     rug=100 * (b.ret < -0.4).mean() if len(b) else np.nan,
                                     fac=100 * b.broad.mean() if b.broad.notna().any() else np.nan,
                                     worst_day=dd.reindex(dsel).min()))
    pd.DataFrame(runs).to_csv(f'{P}/runs_{SUF}.csv', index=False); pd.DataFrame(daily).to_csv(f'{P}/daily_{SUF}.csv', index=False)
    pd.concat(picks, ignore_index=True).to_parquet(f'{P}/picks_{SUF}.parquet')
    print(f'wrote runs/daily/picks_{SUF}')
if __name__ == '__main__':
    main()
