"""DIVERSIFY eval (SIMULATED): V1F (main wallet) alone, each candidate alone (own wallet), and pairs V1F + candidate.
Rules for every wallet: stored ret (+30/-20/120 s unless C5), P&L per leg size*(ret+0.006)-0.0006, max 5 open per wallet
(stackfp cap_keep). Separate wallets: when both wallets hold the same coin, each leg pays half of the 2nd-buy curve impact
(stackfp impact(), V = 30 + s_rsr_sol), i.e. ~0.2 pt each.
Main: V1F fixed line s >= 0.025 (FIX) or yesterday's q98 (DYN); tiers base 0.06375 x [0.5,1,1,1,2] by margin
(edges 0.0065/0.0155/0.0292/0.0549); no purple, no factory veto.
Candidates: flat size (chosen per candidate on TUNE: largest grid size whose worst-seed combined TUNE max DD <= 1.25x V1F's).
env SEEDS=1,2,3,4  TAG=s1|final
"""
import heapq, json, os, sys, numpy as np, pandas as pd
R = '/root/aiden-bot/research'; DV = f'{R}/diversify'; EXT = f'{R}/hotfix/ext/cache'
FX = f'{R}/f1fix/cache/scores'; H2 = f'{R}/hotfix/cache/scores2'; SF = f'{R}/stackfp/cache/scores'; F2 = f'{R}/fac2/cache/scores'
OWN = f'{DV}/cache/scores'
MULT = np.array([0.5, 1, 1, 1, 2]); LIVE = np.array([0.0065, 0.0155, 0.0292, 0.0549]); BASE = 0.06375; FEE = 1.0125; FIXCUT = 0.025
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-25'), 'NEW': ('2026-11-26', '2026-12-01'),
       'D2': ('2026-12-02', '2026-12-02'), 'ALL': ('2026-10-30', '2026-12-02')}
DAYS = pd.date_range('2026-10-30', '2026-12-02').strftime('%Y-%m-%d').tolist()
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]
TAG = os.environ.get('TAG', 's1')
M = pd.read_parquet(f'{EXT}/meta.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs', 's_rsr_sol']).drop_duplicates('mint').set_index('mint')
D2H = (M.ts.max() - 1796169600) / 86400.0
def ndays(a, b): return sum(a <= d <= b for d in DAYS) - (1 - D2H if b >= '2026-12-02' else 0)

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

def impact(g, V, s1, s2):
    ent = (V + s1 / FEE + s2 / FEE) / V
    Vx = np.maximum(30.0, V * np.sqrt(np.maximum(1 + g, 1e-6)))
    ex = 1 - (s1 * (1 + g) + s2 * (1 + g)) / Vx
    return (1 + g) * ex / ent - 1

def src(v, k, d):
    if v == 'V1F': return f'{H2}/V1F_s{k}_{d}.parquet' if d == '2026-12-02' else f'{FX}/V1F_s{k}_{d}.parquet'
    if v == 'base':
        if d == '2026-12-02': return f'{H2}/base_s{k}_{d}.parquet'
        return f'{SF}/base_s{k}_{d}.parquet' if d <= '2026-11-29' else f'{F2}/base_s{k}_{d}.parquet'
    if v == 'ens': return f'{SF}/ens_s{k}_{d}.parquet' if d <= '2026-11-29' else f'{OWN}/ens_s{k}_{d}.parquet'
    if v in ('V4t', 'V4w'):
        f = f'{FX}/{v}_s{k}_{d}.parquet'
        return f if (d < '2026-12-02' and os.path.exists(f)) else f'{OWN}/{v}_s{k}_{d}.parquet'

def scores(v, k):
    fl = [pd.read_parquet(src(v, k, d), columns=['mint', 'day', 's', 'cut', 'cut99']) for d in DAYS if os.path.exists(src(v, k, d))]
    return pd.concat(fl, ignore_index=True).drop_duplicates('mint').set_index('mint')

NM = pd.read_parquet(f'{DV}/cache/nm_prev.parquet').set_index('mint').nm_prev

def with_meta(Y):
    Y = Y.join(M[['ts', 'ret', 'secs', 's_rsr_sol']], how='inner'); Y = Y[np.isfinite(Y.ret)].copy()
    Y['secs'] = Y.secs.fillna(120)
    return Y

def main_picks(k, mode):
    F = scores('V1F', k)
    line = FIXCUT if mode == 'FIX' else F.cut
    Y = with_meta(F[F.s >= line]); m = Y.s - (FIXCUT if mode == 'FIX' else Y.cut)
    Y['size'] = BASE * MULT[np.searchsorted(LIVE, m.to_numpy(), 'left')]
    return Y, F

def cand_picks(name, k, V1=None):
    """-> DataFrame index mint with ts, ret, secs, s_rsr_sol, day (flat unit size)"""
    if name in ('V4t', 'V4w', 'base'):
        F = scores(name, k); return with_meta(F[F.s >= F.cut])
    if name in ('V4t99', 'base99'):
        F = scores(name[:-2], k); return with_meta(F[F.s >= F.cut99])
    if name == 'ens':
        F = scores('ens', k); return with_meta(F[F.s >= F.cut99])
    if name.startswith('FTX'):   # first-time names that V1F (fixed 0.025) does NOT buy: own lower line, 0% coin overlap by design
        Y = cand_picks('FT' + name[3:], k, V1)
        return Y[Y.s < FIXCUT]
    if name.startswith('FT'):   # first-time names (nm_prev == 0) on V1F scores
        F = V1.copy(); F['new'] = (NM.reindex(F.index).fillna(0) == 0).to_numpy()
        rule = name[3:]
        if rule.startswith('fix'):
            return with_meta(F[F.new & (F.s >= float(rule[3:]))])
        q = float(rule[1:]) / 100   # q90 / q95 / q98 of YESTERDAY's first-time-name OOS scores (causal)
        dq = F[F.new].groupby('day').s.quantile(q); prev = dq.shift(1); prev.index = dq.index
        lines = F.day.map(prev)
        return with_meta(F[F.new & lines.notna() & (F.s >= lines)])
    if name == 'NIGHT':   # V1F fixed picks 04-12 UTC (tiers kept, reference)
        Y, _ = main_picks(k, 'FIX'); h = (Y.ts % 86400) // 3600
        return Y[(h >= 4) & (h < 12)].drop(columns=['size'])
    if name == 'X50':     # exits2 rule C (+50/-30/5m) retrained F1, top 2% (data to 25 Nov)
        P = pd.read_parquet(f'{R}/exits2/picks.parquet', columns=['mint', 'day', 'ts', 'ret', 'secs', 'rule', 'seed', 's', 'cut'])
        P = P[(P.rule == 'C') & (P.seed == k) & (P.s >= P.cut)].drop_duplicates('mint').set_index('mint')
        P = P.join(M[['s_rsr_sol']], how='left'); P['secs'] = P.secs.fillna(300)
        return P[np.isfinite(P.ret)][['day', 'ts', 'ret', 'secs', 's_rsr_sol']]
    raise ValueError(name)

def capped(Y, size):
    Y = Y.sort_values('ts'); keep = cap_keep(Y.ts.to_numpy(), Y.secs.to_numpy())
    L = Y[keep].copy(); L['size'] = size if np.isscalar(size) else size[keep]
    return L

def book(L, pen=None):
    r = L.ret.to_numpy() - (0 if pen is None else pen)
    return L['size'].to_numpy() * (r + 0.006) - 0.0006

def pair(A, B, sb):
    """A main legs (sized), B candidate legs at size sb (capped independently). Shared coins: each leg pays half the impact."""
    B = B.copy(); B['size'] = sb
    sh = A.index.intersection(B.index)
    g = A.loc[sh, 'ret'].to_numpy() + 0.006; V = 30.0 + A.loc[sh, 's_rsr_sol'].fillna(0).to_numpy()
    p = (g - impact(g, V, A.loc[sh, 'size'].to_numpy(), np.full(len(sh), sb))) / 2
    pa = pd.Series(0.0, index=A.index); pa.loc[sh] = p
    pb = pd.Series(0.0, index=B.index); pb.loc[sh] = p
    a = pd.DataFrame({'ts': A.ts, 'day': A.day, 'sol': book(A, pa.to_numpy()), 'r': A.ret - pa})
    b = pd.DataFrame({'ts': B.ts, 'day': B.day, 'sol': book(B, pb.to_numpy()), 'r': B.ret - pb})
    return a, b, sh, float(np.mean(p)) if len(p) else 0.0

def stats(df, per):
    a, b = PER[per]; K = df[(df.day >= a) & (df.day <= b)].sort_values('ts'); nd = ndays(a, b)
    return K.sol.sum() / nd, dd(K.sol.to_numpy()), K

SIZES = np.round(np.arange(0.01, 0.12751, 0.005), 4)
CANDS = os.environ.get('CANDS', 'V4t,V4w,V4t99,base99,ens,base,FT_fix0.025,FTX_fix0.015,FTX_fix0.02,FTX_q98,FTX_q95,FT_fix0.02,FT_fix0.015,FT_q98,FT_q95,FT_q90,NIGHT,X50').split(',')

if __name__ == '__main__':
    rows, prow, daily, curves = [], [], [], []
    for k in SEEDS:
        for mode in ('FIX', 'DYN'):
            Yv, Fv = main_picks(k, mode); A = capped(Yv, Yv['size'].to_numpy())
            a0 = pd.DataFrame({'ts': A.ts, 'day': A.day, 'sol': book(A)}); A['rug'] = A.ret < -0.4
            for per in PER:
                s, d, K = stats(a0, per); KA = A[(A.day >= PER[per][0]) & (A.day <= PER[per][1])]
                rows.append(dict(cand=f'V1F_{mode}', seed=k, per=per, size=BASE, sol_day=s, dd=d, buys_day=len(KA) / ndays(*PER[per]),
                                 rug=100 * KA.rug.mean(), pct=100 * K.sol.sum() / KA['size'].sum()))
            for dday, g in a0.groupby('day'): daily.append(dict(main=mode, cand=f'V1F_{mode}', seed=k, day=dday, sol=g.sol.sum()))
            if mode == 'FIX': curves.append(a0.assign(cand='V1F_FIX', seed=k, part='main'))
            for c in CANDS:
                try: Yc = cand_picks(c, k, Fv if mode == 'FIX' else Fv)
                except (FileNotFoundError, ValueError) as e: print('skip', c, k, e); continue
                B0 = capped(Yc, BASE)   # cap does not depend on size
                B0['rug'] = B0.ret < -0.4
                for sb in SIZES:
                    a, b, sh, pen = pair(A, B0, sb)
                    for per in PER:
                        if c == 'X50' and per not in ('TUNE', 'TEST'): continue
                        sa, da, _ = stats(a, per); sbb, dbb, Kb = stats(b, per)
                        comb = pd.concat([a, b]); sc, dc, _ = stats(comb, per)
                        KB = B0[(B0.day >= PER[per][0]) & (B0.day <= PER[per][1])]
                        ov = KB.index.isin(A.index).mean() * 100 if len(KB) else np.nan
                        rugs = KB[KB.rug]; rov = rugs.index.isin(A[A.rug].index).mean() * 100 if len(rugs) else np.nan
                        dA = a[(a.day >= PER[per][0]) & (a.day <= PER[per][1])].groupby('day').sol.sum()
                        dB = b[(b.day >= PER[per][0]) & (b.day <= PER[per][1])].groupby('day').sol.sum().reindex(dA.index).fillna(0)
                        corr = float(np.corrcoef(dA, dB)[0, 1]) if len(dA) > 2 and dB.std() > 0 else np.nan
                        lossd = int((dA < 0).sum()); saved = int(((dA < 0) & (dB > 0)).sum())
                        prow.append(dict(main=mode, cand=c, seed=k, per=per, size=sb, main_sol=sa, main_dd=da, c_sol=sbb, c_dd=dbb,
                                         c_buys=len(KB) / ndays(*PER[per]), c_rug=100 * KB.rug.mean() if len(KB) else np.nan,
                                         c_pct=100 * Kb.sol.sum() / (sb * len(KB)) if len(KB) else np.nan,
                                         comb_sol=sc, comb_dd=dc, overlap=ov, rug_ov=rov, corr=corr, pen=pen, main_lossdays=lossd,
                                         cand_won_on_main_loss=saved))
                    if mode == 'FIX':
                        for dday, g in b.groupby('day'): daily.append(dict(main=mode, cand=c, seed=k, day=dday, size=sb, sol=g.sol.sum()))
                        if abs(sb - 0.065) < 1e-9: curves.append(b.assign(cand=c, seed=k, part='cand', main_r=np.nan))
                print(f'seed {k} {mode} {c}: picks {len(Yc)} capped {len(B0)}', flush=True)
    pd.DataFrame(rows).to_csv(f'{DV}/main_{TAG}.csv', index=False)
    pd.DataFrame(prow).to_csv(f'{DV}/pairs_{TAG}.csv', index=False)
    pd.DataFrame(daily).to_csv(f'{DV}/daily_{TAG}.csv', index=False)
    pd.concat(curves).to_parquet(f'{DV}/curves_{TAG}.parquet')
    print('saved', TAG)
