"""Summary table from eval.py runs: sorted by TEST max DD (mean over seeds), winner rule, wallet check, 2nd-buy impact.
env TAG=final|2seeds -> report_<TAG>.txt, summary_<TAG>.csv"""
import os, numpy as np, pandas as pd
R = '/root/aiden-bot/research/stackfp'; TAG = os.environ.get('TAG', 'final')
G = pd.read_csv(f'{R}/runs_{TAG}.csv'); A = pd.read_csv(f'{R}/agree_{TAG}.csv')
NS = G.seed.nunique(); REF = 'R0F F1 alone +FAC'; WALLET = 3.34
def P(per): return G[G.per == per].set_index(['rule', 'seed'])
rows = []
for rule in G.rule.unique():
    r = dict(rule=rule)
    for per in ('TUNE', 'TEST', 'NEW'):
        g = G[(G.rule == rule) & (G.per == per)]; ref = G[(G.rule == REF) & (G.per == per)].set_index('seed')
        r[f'{per}_sol'] = g.sol.mean(); r[f'{per}_dd'] = g.dd.mean(); r[f'{per}_ddw'] = g.dd.min(); r[f'{per}_worst'] = g.worst.mean()
        r[f'{per}_n'] = g.n.mean(); r[f'{per}_n2'] = g.n2.mean(); r[f'{per}_rug'] = g.rug.mean(); r[f'{per}_pb'] = g.pb.mean()
        r[f'{per}_work'] = g.work.mean(); r[f'{per}_lost'] = g.lost.mean(); r[f'{per}_ent'] = g.ent.mean(); r[f'{per}_ex'] = g.ex.mean()
        r[f'{per}_better'] = int(sum(g.set_index('seed').dd[s] > ref.dd[s] + 1e-12 for s in g.seed))
        r[f'{per}_ppd'] = r[f'{per}_sol'] / abs(r[f'{per}_dd']) if r[f'{per}_dd'] < 0 else np.inf
    r['ddw_all'] = min(r['TUNE_ddw'], r['TEST_ddw'], r['NEW_ddw'])
    rows.append(r)
S = pd.DataFrame(rows).sort_values(['TEST_dd', 'TEST_sol'], ascending=[False, False]).reset_index(drop=True)
S.to_csv(f'{R}/summary_{TAG}.csv', index=False)
ref = S[S.rule == REF].iloc[0]
def short(x): return x.replace(' +FAC', '+F')
L = [f'SIMULATED walk-forward, {NS} seeds ({TAG}). TUNE 30 Oct-16 Nov | TEST 17-25 Nov | NEW 26-29 Nov. SOL/day, max DD = mean over seeds (worst seed).',
     f"Sorted by TEST max DD. 'better' = seeds whose DD beats R0F (= live now: F1 + factory veto 0.3) in TUNE/TEST/NEW.",
     '```',
     f"{'rule':38s} {'TUNE/d':>6s} {'DD':>6s} | {'TEST/d':>6s} {'DD mean/worst':>13s} {'wDay':>6s} | {'NEW/d':>6s} {'DD':>6s} | {'better':>6s} {'TUNEp/DD':>8s} {'TESTp/DD':>8s}"]
for r in S.itertuples():
    L.append(f"{short(r.rule)[:38]:38s} {r.TUNE_sol:+6.3f} {r.TUNE_dd:+6.3f} | {r.TEST_sol:+6.3f} {r.TEST_dd:+6.3f}/{r.TEST_ddw:+6.3f} {r.TEST_worst:+6.3f} | "
             f"{r.NEW_sol:+6.3f} {r.NEW_dd:+6.3f} | {r.TUNE_better}/{r.TEST_better}/{r.NEW_better}  {r.TUNE_ppd:8.2f} {r.TEST_ppd:8.2f}")
L += ['```', 'TEST detail (per day; buys incl. 2nd buys; per buy = mean ret of all legs):', '```',
      f"{'rule':38s} {'buys':>5s} {'2nd':>4s} {'rug%':>5s} {'%/buy':>6s} {'SOLwork':>7s} {'capLost':>7s} {'2nd entry+exit cost':>19s} {'worstSeedDD all':>15s} {'4xDD<=3.34?':>11s}"]
for r in S.itertuples():
    imp = f"{r.TEST_ent*100:5.2f}%+{r.TEST_ex*100:4.2f}%" if np.isfinite(r.TEST_ent) else ''
    L.append(f"{short(r.rule)[:38]:38s} {r.TEST_n:5.0f} {r.TEST_n2:4.0f} {r.TEST_rug*100:5.1f} {r.TEST_pb*100:+6.2f} {r.TEST_work:7.2f} {r.TEST_lost:7.1f} {imp:>19s} "
             f"{r.ddw_all:+15.3f} {('yes' if 4 * abs(r.ddw_all) <= WALLET else 'NO') + f' ({4*abs(r.ddw_all):.2f})':>11s}")
L.append('```')
# winner: DD better than R0F on TUNE and TEST (mean, and >= 3/4 seeds each; 2-seed run: 2/2), SOL/day >= 90% of R0F's in both
need = 3 if NS >= 4 else NS
W = S[(S.rule != REF) & (S.TUNE_dd > ref.TUNE_dd) & (S.TEST_dd > ref.TEST_dd) & (S.TUNE_better >= need) & (S.TEST_better >= need)
      & (S.TUNE_sol >= 0.9 * ref.TUNE_sol) & (S.TEST_sol >= 0.9 * ref.TEST_sol)]
L.append(f"WINNER rule (DD better than R0F on TUNE and TEST, >= {need}/{NS} seeds each, >= 90% of R0F's SOL/day in both): " +
         (', '.join(f"{w.rule} (TUNE {w.TUNE_sol:+.3f}/{w.TUNE_dd:+.3f}, TEST {w.TEST_sol:+.3f}/{w.TEST_dd:+.3f})" for w in W.itertuples()) if len(W) else 'NONE'))
# agreement split inside F1 picks (no cap, F1 sizes)
L += ['F1 picks split by agreement (no cap, F1 sizes, mean over seeds): buys/day, %/buy, rug%, SOL/day', '```']
for per in ('TUNE', 'TEST', 'NEW'):
    g = A[A.per == per].groupby('group')[['n', 'pb', 'rug', 'sol']].mean()
    L.append(per + ': ' + ' | '.join(f"{k} {v.n:.0f} {v.pb*100:+.1f}% {v.rug*100:.0f}% {v.sol:+.3f}" for k, v in g.iterrows()))
L.append('```')
txt = '\n'.join(L); open(f'{R}/report_{TAG}.txt', 'w').write(txt + '\n'); print(txt)
