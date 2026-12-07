"""paper1 eval: each paper model ALONE as a live rule, flat 0.05 SOL/buy, no tiers, no 2nd buys, max 5 open.
P&L/buy = 0.05*(ret+0.006) - 0.0006 (ret = launch table ret at slot 2, +30/-20/120 s; 3 Dec: paper outcomes.jsonl ret).
Buy if s >= cut (yesterday's q98; ens: cut99 = top 1% with non-busy = no score). Pause variant: skip while crash30 >= 0.054
(needs >= 20 revealed launches, as the paper bot). Main = no pause (live has none).
Scores: paper1/cache/scores (base/template/shape/copy all days; fp 30 Nov+; ens 2 Dec+), stackfp/cache/scores
(fp = 'base_s*' and ens 30 Oct-29 Nov), diversify/cache/scores (ens 30 Nov-1 Dec). 3 Dec: paper1/cache/scores3.
usage: SEEDS=1 SUF=s1 python eval.py   -> runs_<SUF>.csv, daily_<SUF>.csv, picks_<SUF>.parquet, report_<SUF>.txt
"""
import os, glob
import numpy as np, pandas as pd
R = '/root/aiden-bot/research'
P = f'{R}/paper1'
SEEDS = [int(x) for x in os.environ.get('SEEDS', '1').split(',')]
SUF = os.environ.get('SUF', 's1')
MODELS = ['base', 'template', 'shape', 'copy', 'ens', 'fp']
THETA = 0.054
SIZE, CAP = 0.05, 5
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'),
       'D2': ('2026-12-02', '2026-12-02'), 'D3': ('2026-12-03', '2026-12-03')}


def period(d):
    for k, (a, b) in PER.items():
        if a <= d <= b:
            return k
    return None


def src_files(m, k):
    fs = []
    if m in ('base', 'template', 'shape', 'copy'):
        fs = glob.glob(f'{P}/cache/scores/{m}_s{k}_*.parquet')
    elif m == 'fp':
        fs = [f for f in glob.glob(f'{R}/stackfp/cache/scores/base_s{k}_*.parquet') if f[-18:-8] <= '2026-11-29']
        fs += [f for f in glob.glob(f'{P}/cache/scores/fp_s{k}_*.parquet') if f[-18:-8] >= '2026-11-30']
    elif m == 'ens':
        fs = [f for f in glob.glob(f'{R}/stackfp/cache/scores/ens_s{k}_*.parquet') if f[-18:-8] <= '2026-11-29']
        fs += [f for f in glob.glob(f'{R}/diversify/cache/scores/ens_s{k}_*.parquet') if '2026-11-30' <= f[-18:-8] <= '2026-12-01']
        fs += [f for f in glob.glob(f'{P}/cache/scores/ens_s{k}_*.parquet') if f[-18:-8] >= '2026-12-02']
    fs += glob.glob(f'{P}/cache/scores3/{m}_s{k}_2026-12-03.parquet')
    return sorted(set(fs))


def maxdd(x):
    c = np.concatenate([[0.0], np.cumsum(x)])
    return float((c - np.maximum.accumulate(c)).min())


def main():
    meta = pd.read_parquet(f'{P}/cache/meta.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs', 'crash30', 'wx_n'])
    m3 = f'{P}/cache/meta3.parquet'
    if os.path.exists(m3):
        meta = pd.concat([meta, pd.read_parquet(m3)], ignore_index=True)
    meta = meta.drop_duplicates('mint').set_index('mint')
    runs, daily, picks = [], [], []
    for m in MODELS:
        for k in SEEDS:
            fs = src_files(m, k)
            if not fs:
                continue
            S = pd.concat([pd.read_parquet(f) for f in fs if len(pd.read_parquet(f))], ignore_index=True)
            cutc = 'cut99' if m == 'ens' else 'cut'
            S = S[S.s >= S[cutc]].copy()
            S = S.join(meta.drop(columns='day'), on='mint', how='inner')
            S = S[S.ret.notna()].sort_values('ts')
            days_avail = sorted(set(pd.concat([pd.read_parquet(f, columns=['day']) for f in fs]).day))
            for pause in (0, 1):
                T = S
                if pause:
                    T = S[~((S.crash30 >= THETA) & (S.wx_n >= 20))]
                # max 5 open: skip while 5 open; a position is open from ts until ts + 1 + secs
                ts = T.ts.to_numpy(); ends = (T.ts + 1 + T.secs.fillna(120)).to_numpy()
                keep = np.zeros(len(T), bool); open_ = []
                for i in range(len(T)):
                    open_ = [e for e in open_ if e > ts[i]]
                    if len(open_) < CAP:
                        keep[i] = True; open_.append(ends[i])
                B = T[keep].copy()
                B['pnl'] = SIZE * (B.ret + 0.006) - 0.0006
                B['per'] = B.day.map(period)
                B['model'] = m; B['seed'] = k; B['pause'] = pause
                picks.append(B[['model', 'seed', 'pause', 'mint', 'day', 'per', 'ts', 's', 'ret', 'pnl']])
                dd = B.groupby('day').pnl.sum().reindex(days_avail, fill_value=0.0)
                for d, v in dd.items():
                    daily.append(dict(model=m, seed=k, pause=pause, day=d, per=period(d), sol=v,
                                      buys=int((B.day == d).sum()), skipped_cap=int(((T.day == d) & ~keep).sum())))
                groups = {**{p: [p] for p in PER}, 'TT': ['TUNE', 'TEST'], 'TTN': ['TUNE', 'TEST', 'NEW'],
                          'ALL': list(PER)}
                for g, ps in groups.items():
                    dsel = [d for d in days_avail if period(d) in ps]
                    if not dsel:
                        continue
                    nd = sum(frac3() if period(d) == 'D3' else 1.0 for d in dsel)
                    b = B[B.per.isin(ps)]
                    dsum = dd.reindex(dsel)
                    runs.append(dict(model=m, seed=k, pause=pause, per=g, days=round(nd, 2), sol=b.pnl.sum(),
                                     sol_day=b.pnl.sum() / nd, dd=maxdd(b.pnl.to_numpy()), buys_day=len(b) / nd,
                                     rug=(b.ret < -0.4).mean() if len(b) else np.nan,
                                     pct_buy=b.ret.mean() if len(b) else np.nan,
                                     worst_day=dsum.min(), worst_day_d=dsum.idxmin(),
                                     cap_skip=int(sum(r['skipped_cap'] for r in daily[-len(days_avail):] if r['day'] in dsel))))
    Rn = pd.DataFrame(runs); Dl = pd.DataFrame(daily); Pk = pd.concat(picks, ignore_index=True)
    Rn.to_csv(f'{P}/runs_{SUF}.csv', index=False); Dl.to_csv(f'{P}/daily_{SUF}.csv', index=False)
    Pk.to_parquet(f'{P}/picks_{SUF}.parquet')
    print(f'wrote runs/daily/picks_{SUF}: {len(Rn)} rows')


def frac3():
    f = f'{P}/cache/meta3.parquet'
    if not os.path.exists(f):
        return 1.0
    t = pd.read_parquet(f, columns=['ts']).ts.max()
    return max(0.05, (t - 1796256000) / 86400)  # 2026-12-03 00:00 UTC = 1796256000


if __name__ == '__main__':
    main()
