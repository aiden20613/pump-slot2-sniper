"""link_all evaluation.
V1F (FAM=v1f): live V1F rule = research/facgate fg.picks_rule + fg.sim (traps/common): buy if score >= q98 of yesterday's
  scores ('dynamic line') or >= fixed 0.025 ('@25'); size 0.0425 x [.5,1,1,1,2] by margin (edges 0.0065/0.0155/0.0292/0.0549),
  max 5 open (slot freed at ts+0.5+secs), P&L = size*(ret+0.006)-0.0006, no crash pause, no factory veto.
  BASE scores: research/facgate/cache/scores/ALL_s<k>_<D> for 30 Oct..3 Dec (the stored walk-forward) + our rebuild for 4-6 Dec.
Paper (FAM=paper): paper1 rule: buy if s >= cut (q98; ens: cut99 = top 1%), flat 0.05, max 5 open (open ts..ts+1+secs),
  P&L = 0.05*(ret+0.006)-0.0006, crash pause (skip while crash30 >= 0.054 with >= 20 revealed) = main; pause=0 reference.
  Baseline scores: paper1 stored (base/template/shape/copy: paper1/cache/scores; ens: stackfp <= 29 Nov, diversify 30 Nov-1 Dec,
  paper1 2 Dec) for 30 Oct..2 Dec + our rebuild for 3-6 Dec (paper1's 3 Dec came from paper-bot inputs; we use the tables).
env FAM SEEDS SUF -> runs_<FAM>_<SUF>.csv daily_<FAM>_<SUF>.csv picks_<FAM>_<SUF>.parquet"""
import os, sys, glob
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/traps')
from common import cap_keep, dd, MULT, LIVE, BASE as BSIZE
R = '/root/aiden-bot/research'; P = f'{R}/link_all'; C = f'{P}/cache'; V = '/root/.hermes/cache/scratch/link_all/V'
FAM = os.environ.get('FAM', 'v1f'); SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]; SUF = os.environ.get('SUF', 's1')
DAYS = pd.date_range('2026-10-30', '2026-12-06').strftime('%Y-%m-%d').tolist()
D0 = [d for d in DAYS if os.environ.get('FROM', '2026-10-30') <= d <= os.environ.get('TO', '2026-12-06')]
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'),
       'D2_6': ('2026-12-02', '2026-12-06')}
def per_of(d):
    for p, (a, b) in PER.items():
        if a <= d <= b: return p
FAC = pd.read_parquet(f'{R}/fplink/cache/fac.parquet').drop_duplicates('mint').set_index('mint')['broad'].astype(float)

def v1f_scores(var, k):
    out = []
    for d in D0:
        if var == 'BASE' and d <= '2026-12-03': f = f'{R}/facgate/cache/scores/ALL_s{k}_{d}.parquet'
        else: f = f'{C}/scores/V_{var}_s{k}_{d}.parquet'
        if not os.path.exists(f): return None
        out.append(pd.read_parquet(f).assign(tday=d))
    return pd.concat(out, ignore_index=True)

def paper_files(m, var, k):
    fs = []
    for d in D0:
        mine = f'{C}/scores/P_{var}_s{k}_{d}.parquet'
        if var == m and d <= '2026-12-02':
            if m == 'ens':
                src = (f'{R}/stackfp/cache/scores/ens_s{k}_{d}.parquet' if d <= '2026-11-29' else
                       f'{R}/diversify/cache/scores/ens_s{k}_{d}.parquet' if d <= '2026-12-01' else f'{R}/paper1/cache/scores/ens_s{k}_{d}.parquet')
            else: src = f'{R}/paper1/cache/scores/{m}_s{k}_{d}.parquet'
            f = src
        else: f = mine
        if not os.path.exists(f): return None
        fs.append(f)
    return fs

def stats(B, days, ndays, per):
    b = B[B.per == per] if per != 'TT' else B[B.per.isin(['TUNE', 'TEST'])]
    nd = ndays
    return dict(sol=b.sol.sum(), sol_day=b.sol.sum() / nd, dd=dd(b.sol.to_numpy()), buys_day=len(b) / nd,
                rug=100 * (b.ret < -0.4).mean() if len(b) else np.nan,
                fac=100 * b.broad.mean() if b.broad.notna().any() else np.nan, money=b['size'].mean() if len(b) else np.nan)

def summarize(B, var, k, extra, runs, daily, picks):
    B = B.copy(); B['per'] = B.tday.map(per_of); B['broad'] = B.mint.map(FAC)
    for kk, vv in extra.items(): B[kk] = vv
    picks.append(B[['mint', 'tday', 'per', 'ts', 's', 'cut', 'ret', 'size', 'sol', 'broad'] + list(extra)].assign(var=var, seed=k))
    ds = B.groupby('tday').sol.sum().reindex(D0, fill_value=0.0)
    nb = B.groupby('tday').size().reindex(D0, fill_value=0)
    for d in D0: daily.append(dict(var=var, seed=k, day=d, per=per_of(d), sol=ds[d], buys=int(nb[d]), **extra))
    for per in list(PER) + ['TT']:
        dsel = [d for d in D0 if (per_of(d) in ('TUNE', 'TEST') if per == 'TT' else per_of(d) == per)]
        if dsel: runs.append(dict(var=var, seed=k, per=per, days=len(dsel), **extra, **stats(B, dsel, len(dsel), per),
                                  worst_day=ds.reindex(dsel).min()))

def main():
    runs, daily, picks = [], [], []
    if FAM == 'v1f':
        MV = pd.read_parquet(f'{V}/MV.parquet').set_index('mint')
        for k in SEEDS:
            for var in os.environ.get('VARS', 'BASE,L,LL').split(','):
                S = v1f_scores(var, k)
                if S is None: print(f'{var} s{k}: incomplete, skipped'); continue
                for line in ('q98', 'f25'):
                    rows = []
                    for d, g in S.groupby('tday'):
                        Dg = g[g.which == 'D']; Lg = g[g.which == 'L']
                        cut = 0.025 if line == 'f25' else float(np.quantile(Lg.s, 0.98))
                        rows.append(Dg[Dg.s.to_numpy() >= cut].assign(cut=cut))
                    Y = pd.concat(rows, ignore_index=True).join(MV[['ts', 'ret', 'secs']], on='mint')
                    Y = Y[np.isfinite(Y.ret)].copy(); Y['secs'] = Y.secs.fillna(120)
                    Y['tier'] = np.searchsorted(LIVE, (Y.s - Y.cut).to_numpy(), 'left')
                    Y = Y.sort_values('ts', kind='stable').reset_index(drop=True)
                    Y['size'] = BSIZE * MULT[Y.tier.to_numpy()]
                    Y = Y[cap_keep(Y.ts.to_numpy(float), Y.secs.to_numpy(float))].copy()
                    Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006
                    summarize(Y, var + ('@25' if line == 'f25' else ''), k, {}, runs, daily, picks)
    else:
        meta = pd.read_parquet(f'{R}/fplink/cache/meta.parquet', columns=['mint', 'ts', 'ret', 'secs', 'crash30', 'wx_n']).set_index('mint')
        for m in os.environ.get('MODELS', 'copy,ens,template,shape,base').split(','):
            for k in SEEDS:
                for var in [m, f'{m}+L', f'{m}+LL']:
                    fs = paper_files(m, var, k)
                    if fs is None: print(f'{var} s{k}: incomplete, skipped'); continue
                    S = pd.concat([pd.read_parquet(f).assign(tday=f[-18:-8]) for f in fs], ignore_index=True)
                    cutc = 'cut99' if m == 'ens' else 'cut'
                    S = S[S.s >= S[cutc]].copy(); S['cut'] = S[cutc]
                    S = S.join(meta, on='mint', how='inner'); S = S[S.ret.notna()].sort_values('ts', kind='stable')
                    for pause in (1, 0):
                        T = S[~((S.crash30 >= 0.054) & (S.wx_n >= 20))] if pause else S
                        ts = T.ts.to_numpy(); ends = (T.ts + 1 + T.secs.fillna(120)).to_numpy()
                        keep = np.zeros(len(T), bool); open_ = []
                        for i in range(len(T)):
                            open_ = [e for e in open_ if e > ts[i]]
                            if len(open_) < 5: keep[i] = True; open_.append(ends[i])
                        B = T[keep].copy(); B['size'] = 0.05; B['sol'] = 0.05 * (B.ret + 0.006) - 0.0006
                        summarize(B, var, k, {'model': m, 'pause': pause}, runs, daily, picks)
    pd.DataFrame(runs).to_csv(f'{P}/runs_{FAM}_{SUF}.csv', index=False); pd.DataFrame(daily).to_csv(f'{P}/daily_{FAM}_{SUF}.csv', index=False)
    if picks: pd.concat(picks, ignore_index=True).to_parquet(f'{P}/picks_{FAM}_{SUF}.parquet')
    print(f'wrote {FAM}_{SUF}: {len(runs)} run rows')
if __name__ == '__main__':
    main()
