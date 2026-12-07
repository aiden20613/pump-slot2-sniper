"""Two-model portfolio (Aiden's idea) vs BASE, live rule, shared max-5-open cap.
 BASE              V1F (ALL), line q98 of yesterday's ALL scores, tiers 0.5/1/1/1/2 x 0.0425 by margin
 CLEAN_<g>         clean V1F (trained on gate-passed coins, facgate C_<g> / facspec C_<g>), line q98 of yesterday's CLEAN scores,
                   gated coins skipped (= facgate CLEAN)
 CS_<g>_q<Q>_x<X>  CLEAN_<g> + SPECIALIST on gated coins: buy if spec score >= q<Q> of yesterday's (LAST) gated-coin spec scores,
                   flat size X x 0.0425 (X = 0.5 / 1); one shared max-5 cap, ordered by launch time
 RS_<g>_q<Q>_x<X>  same but clean side = old V1F + clean re-cut line (no clean retrain; RECUT in facgate)
 CS146_...         specialist without the wave inputs (V1F 146 only) - control
Exit = live +30/-20/120 s at slot 2 (ret), P&L/leg = size*(ret+0.006)-0.0006.
env SEEDS=1 TAG=s1 GATES=DP20+MB50+TRAPT[,DP20]  -> runs_<TAG>.csv legs_<TAG>.parquet rank_<TAG>.csv report_<TAG>.txt choice_<TAG>.csv"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/facgate'); from fg import *       # noqa
from fg import C as GC
R2 = '/root/aiden-bot/research/facspec'; C2 = f'{R2}/cache'
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]; TAG = os.environ.get('TAG', 's1')
GATES = os.environ.get('GATES', 'DP20+MB50+TRAPT').split(',')
SHORT = {'DP20+MB50+TRAPT': 'M3', 'DP20': 'DP20'}
G = load_g()

def load_sc(var, seed):
    out = []
    for d in DAYS:
        f = f'{GC}/scores/{var}_s{seed}_{d}.parquet'
        if not os.path.exists(f): f = f'{C2}/scores/{var}_s{seed}_{d}.parquet'
        if os.path.exists(f): out.append(pd.read_parquet(f).assign(tday=d))
    return pd.concat(out, ignore_index=True) if out else None

def spec_picks(SP, q):
    rows = []
    for d, g in SP.groupby('tday'):
        Lg = g[g.which == 'L']; Dg = g[g.which == 'D']
        cut = float(np.quantile(Lg.s, q)) if len(Lg) else np.inf
        rows.append(Dg[Dg.s >= cut].assign(cut=cut))
    Y = pd.concat(rows, ignore_index=True)[['mint', 'tday', 's', 'cut']]
    Y = Y[Y.mint.isin(G.index)].join(G[['ts', 'ret', 'secs', 'broad', 'fac']], on='mint')
    Y = Y[np.isfinite(Y.ret)].copy(); Y['secs'] = Y.secs.fillna(120)
    return Y

def combo(Yc, Ys, x):
    a = Yc.copy(); a['size'] = BASE * MULT[a.tier.to_numpy()]; a['leg'] = 'clean'
    b = Ys.copy(); b['size'] = BASE * x; b['leg'] = 'spec'; b['tier'] = -1
    Y = pd.concat([a, b], ignore_index=True).sort_values('ts', kind='stable').reset_index(drop=True)
    Y = Y[cap_keep(Y.ts.to_numpy(float), Y.secs.to_numpy(float))].copy()
    Y['sol'] = Y['size'] * (Y.ret + 0.006) - 0.0006; Y['rug'] = Y.ret < -0.4; Y['tp'] = Y.ret >= 0.28; Y['per'] = Y.tday.map(per_of)
    return Y

rows, legs = [], []
for s in SEEDS:
    S = load_sc('ALL', s)
    base = sim(picks_rule(S, G)); base['leg'] = 'base'; V = {'BASE': base}
    for g in GATES:
        sh = SHORT.get(g, g); gm = gate(G, g.replace('+', '|'))
        SC = load_sc(f'C_{g}', s)
        clean_ok = SC is not None and SC.tday.nunique() == len(DAYS)
        Yc = picks_rule(SC, G, gm) if clean_ok else None
        Yr = picks_rule(S, G, gm)
        if clean_ok: V[f'CLEAN_{sh}'] = combo(Yc, Yc.iloc[:0], 1)
        else: print(f'C_{g} seed {s}: clean scores incomplete ({0 if SC is None else SC.tday.nunique()} days)')
        V[f'RECUT_{sh}'] = combo(Yr, Yr.iloc[:0], 1)
        for fset, pre in (('FS', ''), ('F146', '146')):
            f = f'{C2}/spec/{g}_{fset}_s{s}.parquet'
            if not os.path.exists(f): continue
            SP = pd.read_parquet(f)
            for q in (0.98, 0.95, 0.90):
                Ys = spec_picks(SP, q)
                for x in (0.5, 1):
                    tag = f'{sh}_q{int(q*100)}_x{x:g}'
                    if clean_ok: V[f'CS{pre}_{tag}'] = combo(Yc, Ys, x)
                    if fset == 'FS': V[f'RS_{tag}'] = combo(Yr, Ys, x)
                    if fset == 'FS' and x == 1: V[f'SPEC_{tag}'] = combo(Yr.iloc[:0], Ys, x)   # specialist alone (info)
    V = {k: v for k, v in V.items() if v is not None}
    for v, Y in V.items():
        if 'leg' not in Y: Y['leg'] = 'base'
        legs.append(Y[['mint', 'tday', 'ts', 'ret', 'size', 'sol', 'rug', 'tp', 'broad', 's', 'cut', 'leg']].assign(var=v, seed=s))
        for per in PER:
            st = stats(Y, per, base); K = Y[Y.per == per]; nd = NDAYS[per]; sp = K[K.leg == 'spec']
            st.update(spec_buys_day=len(sp) / nd, spec_sol_day=sp.sol.sum() / nd, spec_tp=100 * sp.tp.mean() if len(sp) else np.nan,
                      spec_rug=100 * sp.rug.mean() if len(sp) else np.nan, prof_pct=np.nan)
            rows.append(dict(var=v, seed=s, per=per, **st))
Gr = pd.DataFrame(rows); Gr.to_csv(f'{R2}/runs_{TAG}.csv', index=False); pd.concat(legs).to_parquet(f'{R2}/legs_{TAG}.parquet')
W = Gr.pivot_table(index=['var', 'seed'], columns='per', values=['sol_day', 'dd', 'sol'])
b = W.xs('BASE', level='var'); out = []
for v in Gr['var'].unique():
    w = W.xs(v, level='var'); bb = b.loc[w.index]
    better = ((w['dd']['TUNE'] > bb['dd']['TUNE'] + 1e-9) & (w['dd']['TEST'] > bb['dd']['TEST'] + 1e-9) &
              (w['sol']['TUNE'] + w['sol']['TEST'] >= 0.9 * (bb['sol']['TUNE'] + bb['sol']['TEST'])))
    out.append(dict(var=v, ddTT_worst=min(w['dd']['TUNE'].min(), w['dd']['TEST'].min()),
                    prof_TT=100 * (w['sol']['TUNE'] + w['sol']['TEST']).sum() / (bb['sol']['TUNE'] + bb['sol']['TEST']).sum(),
                    prof_TUNE=100 * w['sol']['TUNE'].sum() / bb['sol']['TUNE'].sum(),
                    pass_seeds=int(better.sum()), n_seeds=len(w),
                    **{f'{p}_{k}': (w['sol_day'][p].mean() if k == 'day' else w['dd'][p].mean() if k == 'dd' else w['dd'][p].min())
                       for p in PER for k in ('day', 'dd', 'ddw')}))
O = pd.DataFrame(out).sort_values(['ddTT_worst', 'prof_TT'], ascending=[False, False]); O.round(3).to_csv(f'{R2}/rank_{TAG}.csv', index=False)
# TUNE-only choice of the specialist line/size per family (CS_M3, RS_M3, CS146_M3, CS_DP20...)
ch = []
for fam in sorted({v.rsplit('_q', 1)[0] for v in O['var'] if '_q' in v}):
    c = O[O['var'].str.startswith(fam + '_q')].copy()
    okc = c[c.prof_TUNE >= 90]
    pick = (okc.sort_values(['TUNE_ddw', 'TUNE_day'], ascending=False) if len(okc) else c.sort_values('TUNE_day', ascending=False)).iloc[0]
    ch.append(dict(family=fam, chosen=pick['var'], rule='best TUNE worst DD with >= 90% BASE TUNE profit' if len(okc) else 'no combo >= 90% TUNE profit -> highest TUNE profit'))
CH = pd.DataFrame(ch); CH.to_csv(f'{R2}/choice_{TAG}.csv', index=False)
M = Gr.groupby(['var', 'per'])[['sol_day', 'dd', 'buys_day', 'rug', 'tp', 'spec_buys_day', 'spec_sol_day', 'spec_tp', 'spec_rug']].mean()
pd.set_option('display.width', 260); pd.set_option('display.max_rows', 800)
with open(f'{R2}/report_{TAG}.txt', 'w') as f:
    f.write(f'seeds {SEEDS}\nRANK (TUNE+TEST worst-seed DD, then profit; pass = better DD TUNE and TEST at >= 90% TUNE+TEST profit)\n')
    f.write(O.round(3).to_string(index=False) + '\n\nTUNE-ONLY CHOICE\n' + CH.to_string(index=False) + '\n\nPER PERIOD (mean of seeds)\n' + M.round(3).to_string() + '\n')
print(open(f'{R2}/report_{TAG}.txt').read())
