"""How today's (2 Dec) factory copy-sprays re-rank under each variant (extended cache to 17:30 UTC, SIMULATED decisions):
coin -> tier the variant would buy at ('.5' '1' '2' by margin edges), '-' not picked, 'v' picked but factory veto P>=0.2.
env SEEDS VARS TAG -> rerank_<TAG>.txt / .csv
"""
import os, numpy as np, pandas as pd
H = '/root/aiden-bot/research/hotfix'
LIVE = np.array([0.0065, 0.0155, 0.0292, 0.0549]); TIER = np.array(['.5', '1', '1', '1', '2'])
SEEDS = [int(s) for s in os.environ.get('SEEDS', '1').split(',')]
VARS = os.environ.get('VARS', 'V1F,V0').split(',')
TAG = os.environ.get('TAG', 's1')
L = pd.read_parquet(f'{H}/ext/pl/launches/2026-12-02.parquet', columns=['mint', 'ts', 'name', 'ret', 's_rsr_sol'])
L = L[L.ts <= 1796232600 - 150].drop_duplicates('mint')
pat = 'tiktok \\| official|^greedy coin$|^groktimus$|^grokami$|^value coin$|^pumpmas$'
S = L[L.name.str.contains(pat, case=False, regex=True, na=False) & (L.s_rsr_sol >= 4)].sort_values('ts').copy()
S['t'] = pd.to_datetime(S.ts, unit='s').dt.strftime('%H:%M:%S')
def sc(v, k):
    f = f'{H}/cache/scores2/{v}_s{k}_2026-12-02.parquet'
    return pd.read_parquet(f).set_index('mint') if os.path.exists(f) else None
cols = []
for k in SEEDS:
    P = pd.read_parquet(f'{H}/cache/det/OLD_s{k}_1202.parquet').set_index('mint').p
    for v in VARS:
        F = sc(v, k)
        if F is None: continue
        f = F.reindex(S.mint); m = (f.s - f.cut).to_numpy(); p = np.nan_to_num(P.reindex(S.mint).to_numpy())
        lab = np.where(m >= 0, np.where(p >= 0.2, 'v', TIER[np.searchsorted(LIVE, np.nan_to_num(m), 'left')]), '-')
        c = f'{v}_s{k}'; S[c] = lab; S[c + '_m'] = m; S[c + '_p'] = p; cols.append(c)
S.to_csv(f'{H}/rerank_{TAG}.csv', index=False)
out = ["2 Dec copy-spray coins (>= 4 SOL in curve at entry), tier bought: 2/1/.5, '-' not picked, 'v' factory-vetoed (P>=0.2). ret = +30/-20/120 s"]
out.append('time     name          ret   ' + ' '.join(f'{c:>10s}' for c in cols))
for _, r in S.iterrows():
    out.append(f"{r.t} {r['name'][:12]:12s} {r.ret*100:+5.0f}% " + ' '.join(f'{r[c]:>10s}' for c in cols))
bad = S.ret < -0.2
out.append('totals over losing copies (ret < -20%): bought (any tier, not vetoed) / at 2x')
for c in cols:
    b = S[c].isin(['.5', '1', '2'])
    out.append(f'  {c:12s} losers bought {int((b & bad).sum()):2d}/{int(bad.sum())}, at 2x {int(((S[c] == "2") & bad).sum()):2d} | winners bought {int((b & ~bad).sum())}/{int((~bad).sum())}')
open(f'{H}/rerank_{TAG}.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
