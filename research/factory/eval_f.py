"""Option grid for the factory detector on Aiden's LIVE rule (same maths as research/traces/eval.py): F1 top 2% (yesterday's q98 cut),
tiers 0.0425 x [0.5,1,1,1,2] by margin s - cut with the live edges, exits +30/-20/120 s (stored ret), max 5 open,
P&L per buy size*(ret + 0.006) - 0.0006.  Detector (det.py) P: VETO t = skip if P >= t; NODBL t = never double size if P >= t.
Missing P (first days, no model) = 0. Reference: generic rug classifier rc.py (rcT) veto 0.3 / 0.2.
Periods: TUNE 30 Oct-16 Nov, TEST 17-25 Nov, NEW 26-28 Nov, D28 = 28 Nov alone, TUNE2 13-20 Nov, TEST2 21-28 Nov.
Choice rules (fixed before looking at TEST / TEST2): among options with TUNE mean max DD better than F1's and TUNE SOL/day >= 90% of
F1's, take the best TUNE SOL/day per |DD|; the same on TUNE2 for TEST2.
-> research/factory/: runs.csv, summary.csv, STAGE_2.txt (also scratch), daily.csv, picks_s1.parquet, curves.parquet, chosen.json
"""
import heapq, os, glob, sys, json, numpy as np, pandas as pd
F = '/root/.hermes/cache/scratch/factory'; O = '/root/aiden-bot/research/factory'; RW = '/root/aiden-bot/research/rugwave/scores'
MULT = np.array([0.5, 1, 1, 1, 2]); LIVE = np.array([0.0065, 0.0155, 0.0292, 0.0549])
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-11-28'), 'D28': ('2026-11-28', '2026-11-28'),
       'TUNE2': ('2026-11-13', '2026-11-20'), 'TEST2': ('2026-11-21', '2026-11-28')}
DAYS = pd.date_range('2026-10-30', '2026-11-28').strftime('%Y-%m-%d').tolist()
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1,2,3,4').split(',')]
THR = (0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6)
DETS = [d for d in os.environ.get('DETS', 'busy_full,top10_full,busy_nonew,top10_nonew').split(',')]
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'ret', 'secs', 'name']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
               if f[-18:-8] >= '2026-10-30'], ignore_index=True).drop_duplicates('mint', keep='first').set_index('mint')
LAB = pd.read_parquet(f'{F}/labels.parquet', columns=['mint', 'fac', 'type']).set_index('mint')
def cap_keep(ts, secs, k=5):
    keep = np.ones(len(ts), bool); h = []
    for i in range(len(ts)):
        t = ts[i] + 0.5
        while h and h[0] <= t: heapq.heappop(h)
        if len(h) >= k: keep[i] = False; continue
        heapq.heappush(h, ts[i] + 0.5 + secs[i])
    return keep
def dd(x):
    c = np.cumsum(x); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
def scores(seed):
    fl = [pd.read_parquet(f'{RW}/F1_s{seed}_{d}.parquet' if d <= '2026-11-25' else f'{F}/scores/F1_s{seed}_{d}.parquet') for d in DAYS]
    P = pd.concat(fl, ignore_index=True); P = P[P.s >= P.cut].copy(); J = L.reindex(P.mint)
    P['ts'] = J.ts.to_numpy(float); P['ret'] = J.ret.to_numpy(); P['secs'] = J.secs.fillna(120).to_numpy(); P['name'] = J.name.to_numpy()
    P['fac'] = LAB.fac.reindex(P.mint).to_numpy(); P['type'] = LAB.type.reindex(P.mint).to_numpy()
    return P[np.isfinite(P.ret)].sort_values('ts').reset_index(drop=True)
def detp(name, seed):
    f = f'{F}/det/{name}_s{seed}.parquet'
    return pd.read_parquet(f).drop_duplicates('mint').set_index('mint').p if os.path.exists(f) else None
def rcp(seed):
    f = f'{F}/rc/F1_rcT_s{seed}.parquet'
    return pd.read_parquet(f).drop_duplicates('mint').set_index('mint').p if os.path.exists(f) else None
if __name__ == '__main__':
    picks = {s: scores(s) for s in SEEDS}
    OPT = {'F1 (live)': ('base', None, None, None)}
    if all(rcp(s) is not None for s in SEEDS):
        for t in (0.2, 0.3): OPT[f'F1 + rug veto {t}'] = ('rug', 'rc', 'VETO', t)
    for dn in DETS:
        if any(detp(dn, s) is None for s in SEEDS): print('missing', dn); continue
        for mode in ('VETO', 'NODBL'):
            for t in THR: OPT[f'FAC-{dn} {mode} {t}'] = (f'FAC-{dn}', dn, mode, t)
        if all(rcp(s) is not None for s in SEEDS):
            for t in (0.05, 0.1, 0.2, 0.3): OPT[f'FAC-{dn} VETO {t} +rug0.3'] = (f'FAC+rug-{dn}', dn, 'VETOR', t)
    rows, daily, curves, keep1 = [], [], {}, []
    PP = {(dn, s): (rcp(s) if dn == 'rc' else detp(dn, s)) for s in SEEDS for dn in set(v[1] for v in OPT.values() if v[1]) | {'rc'}}
    for on, (fam, dn, mode, t) in OPT.items():
        for s in SEEDS:
            Y = picks[s].copy()
            mult = MULT[np.searchsorted(LIVE, (Y.s - Y.cut).to_numpy(), 'left')]
            keep = np.ones(len(Y), bool)
            if dn is not None:
                p = np.nan_to_num(PP[(dn, s)].reindex(Y.mint).to_numpy(), nan=0.0); hi = p >= t
                if mode == 'VETOR': hi = hi | (np.nan_to_num(PP[('rc', s)].reindex(Y.mint).to_numpy(), nan=0.0) >= 0.3)
                if mode in ('VETO', 'VETOR'): keep = ~hi
                else: mult = np.where(hi, np.minimum(mult, 1), mult)
            Y['size'] = 0.0425 * mult; Y = Y[keep]
            Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006
            Y = Y[cap_keep(Y.ts.to_numpy(), Y.secs.to_numpy())]
            dser = Y.groupby('day').sol.sum().reindex(DAYS).fillna(0)
            daily.append(dser.rename(f'{on}|{s}'))
            curves[(on, s)] = Y[['ts', 'sol']]
            if s == 1: keep1.append(Y[['mint', 'name', 'day', 'ts', 's', 'cut', 'ret', 'size', 'sol', 'fac', 'type']].assign(option=on))
            for per, (a, b) in PER.items():
                K = Y[(Y.day >= a) & (Y.day <= b)]; nd = sum(a <= d <= b for d in DAYS)
                rows.append(dict(option=on, family=fam, seed=s, per=per, sol=K.sol.sum() / nd, dd=dd(K.sol.to_numpy()), n=len(K) / nd,
                                 rug=(K.ret < -.4).mean(), fac=(K.fac == 1).mean(), pb=K.ret.mean(), worst=dser.loc[a:b].min()))
    G = pd.DataFrame(rows); G.to_csv(f'{O}/runs.csv', index=False)
    pd.concat(daily, axis=1).to_csv(f'{O}/daily.csv')
    pd.concat(keep1).to_parquet(f'{O}/picks_s1.parquet')
    A = G.groupby(['option', 'family', 'per']).agg(sol=('sol', 'mean'), dd=('dd', 'mean'), ddw=('dd', 'min'), n=('n', 'mean'), rug=('rug', 'mean'),
                                                   fac=('fac', 'mean'), pb=('pb', 'mean'), worst=('worst', 'mean')).reset_index()
    W = A.pivot_table(index=['option', 'family'], columns='per', values=['sol', 'dd', 'ddw', 'n', 'rug', 'fac', 'pb', 'worst'])
    W.columns = [f'{p}_{c}' for c, p in W.columns]; W = W.reset_index()
    base = G[G.option == 'F1 (live)'].set_index(['seed', 'per']).dd
    for per in PER:
        W[f'{per}_better'] = [sum(G[(G.option == o) & (G.seed == s) & (G.per == per)].dd.iloc[0] > base[(s, per)] for s in SEEDS) for o in W.option]
        W[f'{per}_eff'] = W[f'{per}_sol'] / W[f'{per}_dd'].abs().clip(lower=1e-9)
    b = W[W.option == 'F1 (live)'].iloc[0]
    chosen = {}
    for tp in ('TUNE', 'TUNE2'):
        e = W[(W.option != 'F1 (live)') & (W[f'{tp}_dd'] > b[f'{tp}_dd']) & (W[f'{tp}_sol'] >= 0.9 * b[f'{tp}_sol'])]
        for fam in sorted(set(W.family) - {'base'}):
            ef = e[e.family == fam]
            if len(ef): chosen[f'{tp}:{fam}'] = ef.sort_values(f'{tp}_eff', ascending=False).option.iloc[0]
        ef = e[e.family.str.startswith('FAC')]  # incl. FAC+rug combos
        chosen[f'{tp}:overall FAC'] = ef.sort_values(f'{tp}_eff', ascending=False).option.iloc[0] if len(ef) else 'F1 (live)'
    W = W.sort_values(['TEST_dd', 'TEST_sol'], ascending=[False, False])
    W.to_csv(f'{O}/summary.csv', index=False)
    out = [f'SIMULATED walk-forward, {len(SEEDS)} seeds (DD mean/worst seed), live rule, max 5 open. TEST 17-25, TUNE 30 Oct-16, NEW 26-28 (D28 = 28 Nov), TUNE2 13-20, TEST2 21-28 Nov.',
           'TUNE-chosen: ' + ' | '.join(f'{k}={v}' for k, v in chosen.items()),
           f"{'option':30s} TEST/d  DD    wDD   wDay buys rug% fac% /buy  bt | TUNE/d  DD    bt | NEW/d  DD    | D28/d  DD   | TUNE2/d DD   | TEST2/d DD    bt | effTEST"]
    for r in W.itertuples():
        mk = ' *' if r.option in chosen.values() else ''
        out.append(f"{r.option[:30]:30s} {r.TEST_sol:+.3f} {r.TEST_dd:+.3f} {r.TEST_ddw:+.3f} {r.TEST_worst:+.2f} {r.TEST_n:4.0f} {r.TEST_rug*100:4.1f} {r.TEST_fac*100:4.1f} {r.TEST_pb*100:+4.1f}% {r.TEST_better} | "
                   f"{r.TUNE_sol:+.3f} {r.TUNE_dd:+.3f} {r.TUNE_better} | {r.NEW_sol:+.3f} {r.NEW_dd:+.3f} | {r.D28_sol:+.3f} {r.D28_dd:+.3f} | "
                   f"{r.TUNE2_sol:+.3f} {r.TUNE2_dd:+.3f} | {r.TEST2_sol:+.3f} {r.TEST2_dd:+.3f} {r.TEST2_better} | {r.TEST_eff:.2f}{mk}")
    txt = '\n'.join(out); open(f'{O}/STAGE_2.txt', 'w').write(txt + '\n'); open(f'{F}/STAGE_2.txt', 'w').write(txt + '\n'); print(txt)
    json.dump(chosen, open(f'{O}/chosen.json', 'w'), indent=1)
    hrs = np.arange(int(min(c.ts.min() for c in curves.values()) // 3600) * 3600, int(max(c.ts.max() for c in curves.values()) // 3600 + 2) * 3600, 3600)
    C = {}
    for on in OPT:
        ser = [curves[(on, s)].groupby((curves[(on, s)].ts // 3600) * 3600).sol.sum().reindex(hrs).fillna(0).cumsum().values for s in SEEDS]
        C[on] = np.mean(ser, axis=0)
    pd.DataFrame(C, index=hrs).to_parquet(f'{O}/curves.parquet')
