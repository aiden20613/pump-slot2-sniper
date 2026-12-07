"""Decoder parity on SOL launches: my xd.py outputs vs the production factory cache (pipeline-fac x/, rt/) and traps early/."""
import sys, glob, numpy as np, pandas as pd
D = sys.argv[1]; NM = '/root/aiden-bot/research/nonsol-newmodels'; P = '/root/aiden-bot/pipeline-fac/cache'
Tm = pd.read_parquet(f'{NM}/cache/targets.parquet', columns=['mid', 'mint', 'nonsol']); Tp = pd.read_parquet(f'{P}/targets.parquet', columns=['mid', 'mint'])
mm = Tm.set_index('mid').mint; mp = Tp.set_index('mid').mint; ns = set(Tm.mint[Tm.nonsol])
out = []
for kind, pat, cols in (('tr', 'x/tr_{}_*.parquet', ['slot', 'rel', 'sig', 'ei', 'n_te', 'is_buy', 'sol', 'user', 'recv_us', 'outer']),
                        ('rt', 'rt/{}_*.parquet', ['slot', 'rel', 'sig', 'ei', 'n_te', 'is_buy', 'sol', 'user', 'ets', 'vsr', 'vtr', 'recv_us'])):
    A = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{NM}/cache/' + pat.format(D)))]); A['mint'] = A.mid.map(mm)
    B = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{P}/' + pat.format(D)))]); B['mint'] = B.mid.map(mp)
    As = A[~A.mint.isin(ns)]
    if kind == 'rt':   # production rug set = SOL launch tables' rugs; compare on mints present in both
        cm = set(As.mint) & set(B.mint); As = As[As.mint.isin(cm)]; B = B[B.mint.isin(cm)]
    k = ['mint', 'sig', 'ei']
    J = As.merge(B, on=k, how='outer', suffixes=('', '_p'), indicator=True)
    both = J[J._merge == 'both']
    eq = np.mean([(both[c].astype(str) == both[c + '_p'].astype(str)).mean() for c in cols if c not in ('sig', 'ei')])
    out.append(f'{kind} {D}: SOL rows mine {len(As)} prod {len(B)} matched {len(both)} ({len(both)/max(len(B),1):.5f} of prod), mine-only {int((J._merge=="left_only").sum())}, '
               f'prod-only {int((J._merge=="right_only").sum())}; mean column equality on matched {eq:.6f}; '
               + ', '.join(f'{c} {(both[c].astype(str) == both[c + "_p"].astype(str)).mean():.5f}' for c in cols if c not in ('sig', 'ei')))
    if kind == 'tr':
        Nn = A[A.mint.isin(ns)]; out.append(f'  non-SOL tr rows {len(Nn)} launches {Nn.mint.nunique()}, sol(eq) median {Nn.sol.median():.4f} vs SOL {As.sol.median():.4f}')
E = pd.read_parquet(f'{NM}/cache/early/{D}.parquet'); F = pd.read_parquet(f'/root/aiden-bot/research/traps/cache/early/{D}.parquet')
Es = E[~E.mint.isin(ns)]; J = Es.merge(F, on=['mint', 'wallet'], how='outer', suffixes=('', '_t'), indicator=True); b = J[J._merge == 'both']
num = ['early_sol', 'sol_in', 'sol_out', 'mark', 'own_ret', 'known_ts', 'n_tr']
out.append(f'early {D}: SOL rows mine {len(Es)} traps {len(F[~F.mint.isin(ns)])} matched {len(b)}; ' + ', '.join(
    f'{c} {np.mean(np.isclose(b[c].astype(float), b[c + "_t"].astype(float), rtol=1e-9, atol=1e-12, equal_nan=True)):.5f}' for c in num))
En = E[E.mint.isin(ns)]; Fn = F[F.mint.isin(ns)]
out.append(f'  non-SOL early rows mine {len(En)} (own_ret known {En.own_ret.notna().mean():.3f}) vs traps {len(Fn)} (own_ret known {Fn.own_ret.notna().mean():.3f})')
print('\n'.join(out)); open(f'{NM}/logs/parity_x_{D}.txt', 'w').write('\n'.join(out) + '\n')
