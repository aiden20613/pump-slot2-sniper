"""Backtest grid: F1 (live rule) + fp / ens agreement rules, with and without the factory veto 0.3. SIMULATED.
Live rule maths as research/factory/eval_f.py: F1 top 2% (s >= yesterday's q98 cut), tiers 0.0425 x [0.5,1,1,1,2] by F1 margin
(edges 0.0065/0.0155/0.0292/0.0549), stored ret (+30/-20/120 s), P&L per leg size*(ret+0.006)-0.0006, max 5 open
(each leg = one position, held ts+0.5 .. ts+0.5+secs; a coin's 2nd leg needs its own free slot, no 2nd leg without the first).
fp agrees = rugwave-'base' walk-forward (fp's 81 inputs, same seed) s >= its own yesterday-q98 cut, same day.
ens agrees = paper 'ens' walk-forward (5-seed mean, busy-trained, seed set k = seeds 5k-4..5k) s >= q99 cut of LAST.
FAC = skip every leg of a coin with factory P >= 0.3 (det busy_full, same seed; missing P = 0).
2nd-leg price impact (bonding curve, V = 30 + s_rsr_sol virtual SOL at end of slot 1, a lower bound of the slot-2 state, so the
cost is an upper bound): entry avg price x (V+s1'+s2')/V vs the first leg (s' = s/1.0125 after fees); exit: the 2nd tranche is
sold after the first, avg x (1 - (w1+w2)/Vx), w = s*(1+g), Vx = max(30, V*sqrt(1+g)), g = ret+0.006 (price ~ V^2 on the curve).
env SEEDS=1,2,3,4  TAG=final|2seeds
"""
import heapq, os, json, numpy as np, pandas as pd
R = '/root/aiden-bot/research/stackfp'; C = f'{R}/cache'
RW = '/root/aiden-bot/research/rugwave/scores'; E3 = '/root/aiden-bot/research/exits3/cache/scores'
MULT = np.array([0.5, 1, 1, 1, 2]); LIVE = np.array([0.0065, 0.0155, 0.0292, 0.0549]); BASE = 0.0425; FEE = 1.0125
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-11-29')}
DAYS = pd.date_range('2026-10-30', '2026-11-29').strftime('%Y-%m-%d').tolist()
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1,2,3,4').split(',')]
TAG = os.environ.get('TAG', 'final')
M = pd.read_parquet(f'{C}/meta.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs', 's_rsr_sol']).set_index('mint')
LAB = pd.read_parquet(f'{C}/labels.parquet', columns=['mint', 'fac']).drop_duplicates('mint').set_index('mint').fac

def cat(pref, seed):
    fl = []
    for d in DAYS:
        if pref == 'F1': f = f'{RW}/F1_s{seed}_{d}.parquet' if d <= '2026-11-25' else f'{E3}/STORED_s{seed}_{d}.parquet'
        else: f = f'{C}/scores/{pref}_s{seed}_{d}.parquet'
        fl.append(pd.read_parquet(f))
    return pd.concat(fl, ignore_index=True).drop_duplicates('mint').set_index('mint')

def cap_keep(ts, secs, coin, k=5):
    """legs sorted by ts (2nd leg right after its 1st); a 2nd leg is dropped if its first leg was dropped."""
    keep = np.ones(len(ts), bool); h = []; dropped = set()
    for i in range(len(ts)):
        t = ts[i] + 0.5
        while h and h[0] <= t: heapq.heappop(h)
        if len(h) >= k or coin[i] in dropped: keep[i] = False; dropped.add(coin[i]); continue
        heapq.heappush(h, ts[i] + 0.5 + secs[i])
    return keep

def dd(x):
    c = np.cumsum(x); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0

def impact(g, V, s1, s2):
    ent = (V + s1 / FEE + s2 / FEE) / V
    Vx = np.maximum(30.0, V * np.sqrt(np.maximum(1 + g, 1e-6)))
    w1 = s1 * (1 + g); w2 = s2 * (1 + g)
    ex = 1 - (w1 + w2) / Vx
    return (1 + g) * ex / ent - 1, ent - 1, 1 - ex   # g2, entry cost, exit cost

def seed_data(seed):
    F = cat('F1', seed)
    try: B = cat('base', seed)
    except FileNotFoundError:
        if os.environ.get('ALLOW_NO_ENS') != '1': raise
        B = F.iloc[:0].copy()   # stage-1 only (R0/R0F): no fp scores yet
    try: E = cat('ens', seed)
    except FileNotFoundError:
        if os.environ.get('ALLOW_NO_ENS') != '1': raise
        E = None
    P = pd.read_parquet(f'{C}/det/busy_full_s{seed}.parquet').drop_duplicates('mint').set_index('mint').p
    Y = F[F.s >= F.cut].copy()
    Y = Y.join(M[['ts', 'ret', 'secs', 's_rsr_sol']], how='left'); Y = Y[np.isfinite(Y.ret)]
    Y['m1'] = Y.s - Y.cut
    b = B.reindex(Y.index); Y['fp'] = (b.s >= b.cut).to_numpy(); Y['mfp'] = (b.s - b.cut).to_numpy()
    if E is None: Y['ens'] = False
    else: e = E.reindex(Y.index); Y['ens'] = (e.s >= e.cut99).to_numpy()
    Y['p'] = np.nan_to_num(P.reindex(Y.index).to_numpy(), nan=0.0); Y['fac'] = (LAB.reindex(Y.index) == 1).to_numpy()
    Y['secs'] = Y.secs.fillna(120)
    # fp tier edges = quintiles of fp's margin over all fp picks on TUNE (this seed)
    BT = B[(B.day >= PER['TUNE'][0]) & (B.day <= PER['TUNE'][1]) & (B.s >= B.cut)]
    edges = np.quantile(BT.s - BT.cut, [.2, .4, .6, .8]) if len(BT) else np.zeros(4)
    Y['size1'] = BASE * MULT[np.searchsorted(LIVE, Y.m1.to_numpy(), 'left')]
    Y['sizefp'] = BASE * MULT[np.searchsorted(edges, Y.mfp.to_numpy(), 'left')]
    Y = Y.reset_index().sort_values('ts').reset_index(drop=True)
    stats = dict(seed=seed, fp_edges=[float(x) for x in edges], fp_picks_day=float((B.s >= B.cut).sum() / len(DAYS)),
                 ens_picks_day=float((E.s >= E.cut99).sum() / len(DAYS)) if E is not None else None)
    return Y, stats

# rule -> (filter on F1 coins, 2nd leg: None | 'fpflat' | 'fptier' | 'ensflat', factory veto)
BASE_RULES = {
    'R0 F1 alone': (None, None),
    'R1 F1 only if fp agrees': ('fp', None),
    'R2a F1 + 2nd buy if fp (flat)': (None, 'fpflat'),
    'R2t F1 + 2nd buy if fp (fp tiers)': (None, 'fptier'),
    'R3 F1 + 2nd buy if ens (flat)': (None, 'ensflat'),
    'R4 F1 if fp agrees + 2nd buy (flat)': ('fp', 'fpflat'),
    'R5 F1 only if fp AND ens agree': ('fpens', None),
}
RULES = {}
if os.environ.get('ONLY_R0') == '1': BASE_RULES = {'R0 F1 alone': (None, None)}
for k, v in BASE_RULES.items():
    RULES[k] = (*v, False); RULES[k.split(' ', 1)[0] + 'F ' + k.split(' ', 1)[1] + ' +FAC'] = (*v, True)

def legs(Y, filt, second, fac):
    K = Y
    if filt == 'fp': K = K[K.fp]
    elif filt == 'fpens': K = K[K.fp & K.ens]
    if fac: K = K[K.p < 0.3]
    g = K.ret.to_numpy() + 0.006
    A = pd.DataFrame({'mint': K.mint, 'day': K.day, 'ts': K.ts, 'secs': K.secs, 'ret': K.ret, 'size': K.size1, 'leg': 1,
                      'fac': K.fac, 'ent': 0.0, 'ex': 0.0})
    out = [A]
    if second:
        sel = (K.ens if second == 'ensflat' else K.fp).to_numpy()
        Q = K[sel]; s2 = (Q.sizefp if second == 'fptier' else pd.Series(BASE, index=Q.index)).to_numpy()
        V = 30.0 + Q.s_rsr_sol.fillna(0).to_numpy()
        g2, ent, ex = impact(Q.ret.to_numpy() + 0.006, V, Q.size1.to_numpy(), s2)
        out.append(pd.DataFrame({'mint': Q.mint, 'day': Q.day, 'ts': Q.ts + 1e-3, 'secs': Q.secs, 'ret': g2 - 0.006, 'size': s2,
                                 'leg': 2, 'fac': Q.fac, 'ent': ent, 'ex': ex}))
    L = pd.concat(out).sort_values(['ts', 'leg'], kind='stable').reset_index(drop=True)
    L['sol'] = L['size'] * (L.ret + 0.006) - 0.0006
    keep = cap_keep(L.ts.to_numpy(), L.secs.to_numpy(), L.mint.to_numpy())
    return L, keep

if __name__ == '__main__':
    rows, daily, curves, stats, agree = [], [], {}, [], []
    for seed in SEEDS:
        Y, st = seed_data(seed); stats.append(st)
        for per, (a, b) in PER.items():
            K = Y[(Y.day >= a) & (Y.day <= b)]
            for lab, g in (('fp agrees', K[K.fp]), ('F1 only (no fp)', K[~K.fp]), ('ens agrees', K[K.ens]), ('no ens', K[~K.ens])):
                agree.append(dict(seed=seed, per=per, group=lab, n=len(g) / sum(a <= d <= b for d in DAYS), pb=g.ret.mean(), rug=(g.ret < -.4).mean(),
                                  sol=(g.size1 * (g.ret + .006) - .0006).sum() / sum(a <= d <= b for d in DAYS)))
        for rn, (filt, second, fac) in RULES.items():
            L, keep = legs(Y, filt, second, fac)
            Lk = L[keep]
            dser = Lk.groupby('day').sol.sum().reindex(DAYS).fillna(0); daily.append(dser.rename(f'{rn}|{seed}'))
            curves[(rn, seed)] = Lk[['ts', 'sol']].reset_index(drop=True)
            for per, (a, b) in PER.items():
                nd = sum(a <= d <= b for d in DAYS)
                Kp = Lk[(Lk.day >= a) & (Lk.day <= b)]; Lp = L[(L.day >= a) & (L.day <= b)]
                kl = keep[((L.day >= a) & (L.day <= b)).to_numpy()]
                st2 = Kp[Kp.leg == 2]
                rows.append(dict(rule=rn, seed=seed, per=per, sol=Kp.sol.sum() / nd, dd=dd(Kp.sol.to_numpy()), worst=dser.loc[a:b].min(),
                                 n=len(Kp) / nd, n2=len(st2) / nd, rug=(Kp.ret < -.4).mean(), fac=Kp.fac.mean(), pb=Kp.ret.mean(),
                                 work=Kp['size'].sum() / nd, lost=(~kl).sum() / nd,
                                 ent=st2.ent.mean() if len(st2) else np.nan, ex=st2.ex.mean() if len(st2) else np.nan))
        print('seed', seed, 'done', flush=True)
    G = pd.DataFrame(rows); G.to_csv(f'{R}/runs_{TAG}.csv', index=False)
    pd.concat(daily, axis=1).to_csv(f'{R}/daily_{TAG}.csv')
    pd.DataFrame(agree).to_csv(f'{R}/agree_{TAG}.csv', index=False)
    json.dump(stats, open(f'{R}/stats_{TAG}.json', 'w'), indent=1)
    pd.concat([c.assign(rule=k[0], seed=k[1]) for k, c in curves.items()]).to_parquet(f'{R}/curves_{TAG}.parquet')
    print('wrote', TAG)
