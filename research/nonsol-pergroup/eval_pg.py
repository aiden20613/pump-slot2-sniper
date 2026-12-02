"""Evaluate per-group models (G1/G2/G3) vs REFERENCE (pooled C, per-group cutoff) on the same quote group, same rules.
Buys = ESTABLISHED rows of group G on day D with s >= cut (q98/q99 of LAST's established G scores of the same model); no trade for G
on D when LAST has < 200 established G rows (n_last). P&L at 0.05 SOL = 0.05*(ret+0.006)-0.00066 (nonsol-exits/eval.py);
swap: fix = -0.0005 SOL/trade, stress = 0.5%/leg. DD = max drawdown of cumulative 0.05 P&L in the period (ts order).
TUNE choice per group (G1-3 x q98/q99, seed means): TUNE SOL/day > 0, then best TUNE DD (rounded 0.01), then TUNE SOL/day.
    SEEDS=11,22 python eval_pg.py [tag]   -> runs.csv, agg.csv, choice.json, daily.csv, skips.csv, tables.txt (tag prefix)
"""
import glob, json, os, sys
import numpy as np, pandas as pd
R = '/root/aiden-bot/research/nonsol-pergroup'; E = '/root/aiden-bot/research/nonsol-exits'
TAG = sys.argv[1] if len(sys.argv) > 1 else ''
SEEDS = [int(x) for x in os.environ.get('SEEDS', '11,22').split(',')]
GROUPS = ['PUMP', 'xStocks', 'SPCX', 'TTWO', 'other']
ALLD = pd.date_range('2026-10-30', '2026-11-29').strftime('%Y-%m-%d').tolist()
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-24'), 'EXT': ('2026-11-25', '2026-11-29'),
       'TEST+EXT': ('2026-11-17', '2026-11-29'), 'ALL': ('2026-10-30', '2026-11-29')}
for d in pd.date_range('2026-11-17', '2026-11-29').strftime('%Y-%m-%d'): PER[d[5:]] = (d, d)
QS = {'q98': ('cut98', 0.98), 'q99': ('cut99', 0.99)}
MINLAST = 200
def sol05(r): return 0.05 * (r + 0.006) - 0.0006 - 0.00006
def stress(r): return sol05(r) - 0.005 * 0.05 * (2 + r + 0.006)
WHY = {'take profit': 0, 'stop loss': 1, 'time limit': 2}

T = pd.read_parquet(f'{E}/table.parquet', columns=['mint', 'ts', 'day', 'ret', 'why', 'secs', 'curve_end', 'qgroup', 'established',
                                                   'nonsol', 'recreated', 'gap'])
dup = T.mint.duplicated(keep='first'); recre = T.mint.duplicated(keep=False) & ~dup
T = T[~dup & ~recre & ~T.gap.fillna(False).astype(bool) & T.ret.notna() & T.nonsol].set_index('mint')
sizes = T.groupby('qgroup').agg(rows=('day', 'size'), established=('established', 'sum'))
oosz = T[T.day >= '2026-10-30'].groupby('qgroup').agg(oos_rows=('day', 'size'), oos_est=('established', 'sum'))
sizes = sizes.join(oosz); sizes['est_per_day_oos'] = sizes.oos_est / 31

def stats(x, pdays):
    x = x.sort_values('ts'); r = x.ret.to_numpy(); s = sol05(r); y = np.cumsum(s); n = len(x)
    dd = float(min(0.0, (y - np.maximum.accumulate(np.r_[0, y])[1:]).min())) if n else 0.0
    day = pd.Series(s, index=x.day.values).groupby(level=0).sum().reindex(pdays).fillna(0)
    return dict(buys=n, buys_day=n / len(pdays), pct_buy=r.mean() * 100 if n else np.nan, sol05_day=s.sum() / len(pdays),
                sol05_fix_day=(s - 0.0005).sum() / len(pdays), sol05_stress_day=stress(r).sum() / len(pdays), dd05=dd,
                worst05=day.min(), pos_days=int((day > 0).sum()), win=(r > 0).mean() if n else np.nan,
                crash_share=(r < -0.4).mean() if n else np.nan, tp_share=(x.why == 0).mean() if n else np.nan,
                ce_share=x.ce.mean() if n else np.nan)

def attach(P):
    J = T.loc[P.mint]
    return P.assign(ret=J.ret.to_numpy(), ts=J.ts.to_numpy(), why=J.why.map(WHY).to_numpy(), ce=J.curve_end.to_numpy(bool),
                    est=J.established.to_numpy(bool), qgroup=J.qgroup.to_numpy())

def group_picks(v, seed, G):
    f = f'{R}/scores/{v}_s{seed}_{G}.parquet'
    if not os.path.exists(f): return None
    sc = attach(pd.read_parquet(f)); out = {}
    for q, (cn, _) in QS.items():
        out[q] = sc[(sc.s >= sc[cn]) & sc.est & (sc.n_last >= MINLAST)]
    return out, sc.groupby('day').n_last.first()

def ref_picks(seed):
    fs = [f'{R}/ref/C_s{seed}_{d}.parquet' for d in ALLD]
    if not all(os.path.exists(f) for f in fs): return None
    out = {(G, q): [] for G in GROUPS for q in QS}; out.update({('pooled', 'q98'): []}); nl = {}
    for d, f in zip(ALLD, fs):
        X = pd.read_parquet(f); L = X[(X.kind == 'last') & X.established]
        st = pd.read_parquet(f'{E}/scores/BASE/C_s{seed}_{d}.parquet')    # the stored current picks' scores (parity 1e-15)
        st = attach(st); st = st[st.est]
        out[('pooled', 'q98')].append(st[st.s >= st.cut98])
        for G in GROUPS:
            lg = L[L.qgroup == G].s.to_numpy(); nl[(G, d)] = len(lg)
            if len(lg) < MINLAST: continue
            for q, (_, qq) in QS.items():
                c = np.quantile(lg, qq); x = st[(st.qgroup == G) & (st.s >= c)]
                out[(G, q)].append(x)
    return {k: (pd.concat(v) if v else None) for k, v in out.items()}, nl

rows, picks, nlast = [], [], {}
def add(G, v, q, seed, P):
    P = P.copy(); picks.append(P[['mint', 'ts', 'day', 'ret', 'qgroup', 'why', 'ce']].assign(group=G, variant=v, q=q, seed=seed))
    for per, (a, b) in PER.items():
        pdays = [d for d in ALLD if a <= d <= b]
        rows.append(dict(group=G, variant=v, q=q, seed=seed, period=per, **stats(P[(P.day >= a) & (P.day <= b)], pdays)))

for seed in SEEDS:
    for v in ('G1', 'G2', 'G3', 'G1sh', 'G2sh', 'G3sh'):
        for G in GROUPS:
            r = group_picks(v, seed, G)
            if r is None: continue
            pk, nl = r
            for d, n in nl.items(): nlast[(G, d)] = n
            for q, P in pk.items(): add(G, v, q, seed, P)
    rr = ref_picks(seed)
    if rr is not None:
        pk, nl = rr
        for (G, q), P in pk.items():
            if P is not None: add(G, 'REF' if G != 'pooled' else 'C pooled', q, seed, P)
        for k, n in nl.items(): nlast.setdefault(k, n)
Rn = pd.DataFrame(rows)
K = ['group', 'variant', 'q', 'period']
M = ['buys_day', 'pct_buy', 'sol05_day', 'sol05_fix_day', 'sol05_stress_day', 'dd05', 'worst05', 'pos_days', 'win', 'crash_share', 'tp_share', 'ce_share']
def agg(Rn):
    A = Rn.groupby(K)[M].mean()
    return A.join(Rn.groupby(K).agg(sol05_min=('sol05_day', 'min'), sol05_max=('sol05_day', 'max'), dd05_worst=('dd05', 'min'),
                                    dd05_best=('dd05', 'max'), pct_min=('pct_buy', 'min'), pct_max=('pct_buy', 'max'),
                                    seeds=('seed', 'nunique'))).reset_index()

# ---- skips (LAST < 200 established rows of the group)
sk = pd.Series(nlast).rename('n_last').reset_index().rename(columns={'level_0': 'group', 'level_1': 'day'})
sk['skip'] = sk.n_last < MINLAST
skp = []
for G in GROUPS:
    for per in ('TUNE', 'TEST', 'EXT', 'ALL'):
        a, b = PER[per]; x = sk[(sk.group == G) & (sk.day >= a) & (sk.day <= b)]
        skp.append(dict(group=G, period=per, days=len(x), skipped=int(x.skip.sum()), median_n_last=float(x.n_last.median()) if len(x) else np.nan))
SK = pd.DataFrame(skp)

# ---- TUNE choice per group
A = agg(Rn); ch = {}
for G in GROUPS:
    c = A[(A.group == G) & A.variant.isin(['G1', 'G2', 'G3']) & (A.period == 'TUNE')].copy()
    c = c[c.seeds == len(SEEDS)]
    pos = c[c.sol05_day > 0].copy()
    if not len(pos): ch[G] = None; continue
    pos['ddr'] = pos.dd05.round(2)
    b = pos.sort_values(['ddr', 'sol05_day'], ascending=[False, False]).iloc[0]
    ch[G] = dict(variant=b.variant, q=b.q, tune_sol05_day=float(b.sol05_day), tune_dd05=float(b.dd05))
# combined: chosen picks per group, and REF q98 on the same groups / all groups
PK = pd.concat(picks, ignore_index=True) if picks else pd.DataFrame()
chosen = [G for G in GROUPS if ch.get(G)]
for seed in SEEDS:
    sel = [PK[(PK.group == G) & (PK.variant == ch[G]['variant']) & (PK.q == ch[G]['q']) & (PK.seed == seed)] for G in chosen]
    if sel: add('COMBINED', 'chosen', 'mix', seed, pd.concat(sel))
    for gs, name in ((chosen, 'REF same groups'), (GROUPS, 'REF all 5')):
        x = PK[PK.group.isin(gs) & (PK.variant == 'REF') & (PK.q == 'q98') & (PK.seed == seed)]
        if len(x) and gs: add('COMBINED', name, 'q98', seed, x)
    for v in ('G1', 'G2', 'G3'):
        x = PK[(PK.variant == v) & (PK.q == 'q98') & (PK.seed == seed) & PK.group.isin(GROUPS)]
        if len(x): add('COMBINED', f'{v} all 5', 'q98', seed, x)
# SOL F1 q98 (live SOL bot) from nonsol-exits/picks.parquet
SP = pd.read_parquet(f'{E}/picks.parquet', filters=[('src', '==', 'sol')], columns=['mint', 'ts', 'day', 'ret', 'why', 'seed'])
SP = SP.assign(ce=False)
for seed in SEEDS:
    x = SP[SP.seed == seed]
    if len(x):
        picks.append(x[['mint', 'ts', 'day', 'ret', 'why', 'ce']].assign(qgroup='SOL', group='SOL', variant='SOL F1', q='q98', seed=seed))
        for per, (a, b) in PER.items():
            pdays = [d for d in ALLD if a <= d <= b]
            rows.append(dict(group='SOL', variant='SOL F1', q='q98', seed=seed, period=per, **stats(x[(x.day >= a) & (x.day <= b)], pdays)))
Rn = pd.DataFrame(rows); A = agg(Rn)
PK = pd.concat(picks, ignore_index=True)
Rn.to_csv(f'{R}/{TAG}runs.csv', index=False); A.to_csv(f'{R}/{TAG}agg.csv', index=False); SK.to_csv(f'{R}/{TAG}skips.csv', index=False)
json.dump({'seeds': SEEDS, 'choice': ch}, open(f'{R}/{TAG}choice.json', 'w'), indent=1)
PK['sol05'] = sol05(PK.ret)
D = PK.groupby(['group', 'variant', 'q', 'seed', 'day']).sol05.sum().unstack('day').reindex(columns=ALLD).fillna(0).stack()
D.rename('sol05').reset_index().to_csv(f'{R}/{TAG}daily.csv', index=False)

# ---- tables
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 2000); pd.set_option('display.max_columns', 40)
L = []
L.append(f'SEEDS {SEEDS}; sizes (wf.py rows, non-SOL; oos = 10-30..11-29):\n' + sizes.round(1).to_string())
L.append('\nSKIPPED trading days (LAST < 200 established rows of the group):\n' + SK.pivot(index='group', columns='period', values='skipped').to_string()
         + '\nmedian n_last (ALL): ' + ', '.join(f'{r.group} {r.median_n_last:.0f}' for r in SK[SK.period == 'ALL'].itertuples()))
L.append('\nTUNE choice: ' + json.dumps(ch))
def fmt(x):
    return (f'{x.buys_day:6.1f} {x.pct_buy:+6.2f} {x.sol05_day:+7.4f} [{x.sol05_min:+.4f}..{x.sol05_max:+.4f}] DD {x.dd05:+.3f} '
            f'(worst {x.dd05_worst:+.3f}) wd {x.worst05:+.3f} cr {x.crash_share*100 if x.crash_share==x.crash_share else 0:4.1f}% '
            f'fix {x.sol05_fix_day:+.4f} str {x.sol05_stress_day:+.4f}')
for per in ('TUNE', 'TEST', 'EXT', 'TEST+EXT', 'ALL'):
    L.append(f'\n== {per}: buys/d  %/buy  SOL/d@0.05 [seed min..max]  DD (worst seed)  worst day  crash%  swap fix / stress SOL/d')
    x = A[A.period == per].sort_values(['group', 'variant', 'q'])
    for r in x.itertuples():
        L.append(f'{r.group:9s} {r.variant:16s} {r.q:4s} ' + fmt(r))
L.append('\n== per day TEST+EXT, SOL at 0.05 (seed mean): chosen per group + REF q98 + combined + SOL')
dd = [k for k in PER if k[:2] == '11' and '-' in k and len(k) == 5]
keyrows = [(G, ch[G]['variant'], ch[G]['q']) for G in chosen] + [(G, 'REF', 'q98') for G in GROUPS] + \
          [('COMBINED', 'chosen', 'mix'), ('COMBINED', 'REF same groups', 'q98'), ('COMBINED', 'REF all 5', 'q98'), ('SOL', 'SOL F1', 'q98')]
hdr = f'{"":38s}' + ''.join(f'{d:>8s}' for d in dd); L.append(hdr)
for G, v, q in keyrows:
    x = A[(A.group == G) & (A.variant == v) & (A.q == q)].set_index('period')
    if not len(x): continue
    L.append(f'{G + " " + v + " " + q:38s}' + ''.join(f'{x.sol05_day.get(d, np.nan):+8.3f}' for d in dd))
open(f'{R}/{TAG}tables.txt', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L[:4])); print('runs', len(Rn))
