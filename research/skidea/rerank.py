"""How today's (2 Dec) factory copy-sprays re-rank under each skidea variant (SIMULATED decisions, ext cache to 17:30 UTC).
Label per coin: '2' / '1' / '.5' = bought at that tier (1st leg; '+' = purple 2nd leg too), 'x' = picked but skipped by the rule
(veto / rolling cut / no consensus), 'c' = dropped by max-5 cap, '-' = not picked by the scorer.
usage: rerank.py TAG "VAR1,VAR2,..."   (VAR = scorer|rule as in runs_<TAG>.csv) -> rerank_<TAG>.txt
"""
import sys, numpy as np, pandas as pd
K = '/root/aiden-bot/research/skidea'; H = '/root/aiden-bot/research/hotfix'
TAG = sys.argv[1]; VARS = sys.argv[2].split(',')
TIER = np.array(['.5', '1', '1', '1', '2'])
L = pd.read_parquet(f'{H}/ext/pl/launches/2026-12-02.parquet', columns=['mint', 'ts', 'name', 'ret', 's_rsr_sol'])
L = L[L.ts <= 1796232600 - 150].drop_duplicates('mint')
pat = 'tiktok \\| official|^greedy coin$|^groktimus$|^grokami$|^value coin$|^pumpmas$'
S = L[L.name.str.contains(pat, case=False, regex=True, na=False) & (L.s_rsr_sol >= 4)].sort_values('ts').copy()
S['t'] = pd.to_datetime(S.ts, unit='s').dt.strftime('%H:%M:%S')
P = pd.read_parquet(f'{K}/picks_{TAG}.parquet'); P = P[P.day == '2026-12-02']
G = pd.read_parquet(f'{K}/legs_{TAG}.parquet', columns=['mint', 'day', 'leg', 'tier', 'var', 'seed']); G = G[G.day == '2026-12-02']
seeds = sorted(P.seed.unique()); cols = []
for v in VARS:
    sc, rule = v.split('|')
    for k in seeds:
        Pk = P[(P.scorer == sc) & (P.seed == k)].set_index('mint'); Gk = G[(G['var'] == v) & (G.seed == k)]
        if 'k_' + rule not in Pk.columns: continue
        l1 = Gk[Gk.leg == 1].set_index('mint').tier; l2 = set(Gk[Gk.leg == 2].mint)
        lab = []
        for m in S.mint:
            if m not in Pk.index: lab.append('-')
            elif not bool(Pk.at[m, 'k_' + rule]): lab.append('x')
            elif m not in l1.index: lab.append('c')
            else: lab.append(TIER[int(l1[m])] + ('+' if m in l2 else ''))
        c = f'{v}' + (f' s{k}' if len(seeds) > 1 else ''); S[c] = lab; cols.append(c)
out = ["2 Dec copy-spray coins (>= 4 SOL in curve at entry). 2/1/.5 = bought at that tier, + = purple 2nd buy too,",
       "x = picked but skipped by the rule, c = max-5 cap, - = not picked. ret = +30/-20/120 s. SIMULATED."]
w = max(len(c) for c in cols) if cols else 8
out.append(f"{'time':8s} {'name':12s} {'ret':>5s}  " + ' '.join(f'{i:>3d}' for i in range(len(cols))))
for _, r in S.iterrows():
    out.append(f"{r.t} {r['name'][:12]:12s} {r.ret*100:+4.0f}%  " + ' '.join(f'{r[c]:>3s}' for c in cols))
bad = S.ret < -0.2
out.append('columns / losing copies (ret < -20%) bought, at 2x | winners bought:')
for i, c in enumerate(cols):
    b = S[c].str.match(r'^(\.5|1|2)')
    out.append(f'{i:3d} {c:{w}s} losers {int((b & bad).sum()):2d}/{int(bad.sum())}, at 2x {int((S[c].str.startswith("2") & bad).sum()):2d} | '
               f'winners {int((b & ~bad).sum())}/{int((~bad).sum())}')
open(f'{K}/rerank_{TAG}.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
