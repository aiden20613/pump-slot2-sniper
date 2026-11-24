"""The 16 F1 fast inputs from `aiden-live rugmem-replay --fast` (tracker only, decision = first line of slot >= create
slot + 2, before its events) vs learner/f1_daily.py / build.py, per input, on one day.

    python check_fast_replay.py REPLAY.jsonl DAY FAST_PARQUET
"""
import json, sys
import numpy as np, pandas as pd

rp, day, fastp = sys.argv[1:4]
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]
R = pd.DataFrame([r for r in map(json.loads, open(rp)) if r['type'] == 'dec'])
d0 = pd.Timestamp(day, tz='UTC').timestamp()
R = R[(R.t0 >= d0) & (R.t0 < d0 + 86400)]
P = pd.read_parquet(fastp)
P = P[P.day == day]
L = pd.read_parquet(f'/root/aiden-bot/pipeline/launches/{day}.parquet', columns=['mint', 'gap', 'name'])
P = P.assign(gap=L.gap.values, name=L.name.values) if len(L) == len(P) else P.merge(L.drop_duplicates('mint'), on='mint')
print(f'{day}: table {len(P)} rows ({P.recreated.sum()} re-created copies, {P.gap.sum()} gap launches); replay decisions {len(R)} '
      f'({R.mint.duplicated().sum()} repeated mints)')
# first copy vs first decision; re-created copies vs the later decisions of the same mint
Pf = P[~P.recreated]; Rf = R.drop_duplicates('mint', keep='first')
M = Pf.merge(Rf[['mint', 'fast']], on='mint', how='inner')
print(f'   matched {len(M)}; table launches without a replay decision {(~Pf.mint.isin(Rf.mint)).sum()}')
Pr = P[P.recreated]
if len(Pr):
    Rr = R[R.mint.duplicated(keep='first')].drop_duplicates('mint')
    Mr = Pr.merge(Rr[['mint', 'fast']], on='mint', how='inner')
    print(f'   re-created copies: {len(Pr)} in the table, {len(Rr)} second decisions in the replay, matched {len(Mr)}')
    M = pd.concat([M, Mr], ignore_index=True)
FA = np.array([[np.nan if v is None else v for v in x] for x in M.fast], float)
allok = np.ones(len(M), bool)
for j, c in enumerate(FAST):
    a, b = FA[:, j], M[c].to_numpy(float)
    ok = (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= (0 if c.split('_', 1)[1] in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60') else 1e-9))
    allok &= ok
    print(f'   {c:14} {ok.mean()*100:8.4f}%  ({(~ok).sum()} differ)')
print(f'   all 16 equal on {allok.mean()*100:.4f}% of {len(M)} launches; gap launches all equal {allok[M.gap.fillna(False).to_numpy(bool)].mean()*100 if M.gap.any() else float("nan"):.2f}%')
if (~allok).any():
    B = M[~allok]
    for j, c in enumerate(FAST):
        a, b = FA[~allok, j], B[c].to_numpy(float)
        d = ~((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= 1e-9))
        B = B.assign(**{c + '_x': [f'{x}->{y}' if z else '' for x, y, z in zip(b, a, d)]})
    xs = [c for c in B.columns if c.endswith('_x') and (B[c] != '').any()]
    print('   differing (build.py -> live):'); print(B[['mint', 'name', 'ts', 'gap', 'recreated'] + xs].head(30).to_string(index=False))
