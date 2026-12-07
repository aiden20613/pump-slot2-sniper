"""V0 parity: f1fix wf.py V0 (NT=2) vs stored live-harness F1 scores (fac2 1 Dec, exits3 STORED 27 Nov, fastrug 2 Dec 00-12h) and
fp 'base' 2 Dec vs fastrug; plus live bot 2 Dec scores (data-live/decisions.jsonl, after 01:00 UTC when the 2 Dec model was live)."""
import json, os, numpy as np, pandas as pd
C = '/root/aiden-bot/research/f1fix/cache/scores'
P = [('V0_s1_2026-12-01', '/root/aiden-bot/research/fac2/cache/scores/F1_s1_2026-12-01.parquet'),
     ('V0_s1_2026-11-27', '/root/aiden-bot/research/exits3/cache/scores/STORED_s1_2026-11-27.parquet'),
     ('V0_s1_2026-12-02', '/root/aiden-bot/research/fastrug/cache/scores/F1_s1_2026-12-02.parquet'),
     ('base_s1_2026-12-02', '/root/aiden-bot/research/fastrug/cache/scores/base_s1_2026-12-02.parquet')]
out = []
for a, b in P:
    if not os.path.exists(f'{C}/{a}.parquet'): continue
    A = pd.read_parquet(f'{C}/{a}.parquet').set_index('mint'); B = pd.read_parquet(b).set_index('mint')
    c = A.index.intersection(B.index)
    out.append(f'{a}: rows {len(A)} vs stored {len(B)}, common {len(c)}, max |ds| {float(np.abs(A.s[c] - B.s[c]).max()):.2e}, '
               f'cut {A.cut.iloc[0]:.6f} vs {B.cut.iloc[0]:.6f}, same picks {((A.s[c] >= A.cut[c]) == (B.s[c] >= B.cut[c])).mean()*100:.2f}%')
E1 = 1796169600
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if (d.get('at') or 0) >= E1 + 3600 and d.get('score') is not None: D[d['mint']] = d
L = pd.DataFrame([dict(mint=m, live_s=d['score'], live_cut=d.get('cut')) for m, d in D.items()]).set_index('mint')
S = pd.read_parquet(f'{C}/V0_s1_2026-12-02.parquet').set_index('mint'); j = L.join(S, how='inner')
out.append(f'LIVE bot 2 Dec (01:00-12:57): {len(j)} launches joined, max |live - V0| {float((j.live_s - j.s).abs().max()):.2e}, live cut {j.live_cut.median():.6f} vs V0 cut {S.cut.iloc[0]:.6f}, same buy decision {((j.live_s >= j.live_cut) == (j.s >= j.cut)).mean()*100:.2f}%')
open('/root/aiden-bot/research/f1fix/parity.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
