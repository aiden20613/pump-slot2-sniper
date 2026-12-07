import json, pandas as pd, numpy as np
a = pd.read_parquet('/root/aiden-bot/research/fac2/cache/scores/F1_s1_2026-12-01.parquet').set_index('mint')
b = pd.read_parquet('/root/aiden-bot/research/fastrug/cache/scores/F1_s1_2026-12-01.parquet').set_index('mint')
c = a.index.intersection(b.index)
print('F1 s1 1 Dec parity: rows', len(a), len(b), 'max |ds|', float(np.abs(a.s[c] - b.s[c]).max()), 'cut', a.cut.iloc[0], b.cut.iloc[0])
S = pd.read_parquet('/root/aiden-bot/research/fastrug/cache/scores/F1_s1_2026-12-02.parquet').set_index('mint')
E1 = 1796169600
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if (d.get('at') or 0) >= E1 + 3600 and d.get('score') is not None: D[d['mint']] = d
L = pd.DataFrame([dict(mint=m, live_s=d['score'], live_cut=d.get('cut'), want=bool(d.get('want'))) for m, d in D.items()]).set_index('mint')
j = L.join(S, how='inner')
print('2 Dec (after 01:00) live decisions', len(L), 'joined', len(j), 'corr', j[['live_s', 's']].corr().iloc[0, 1], 'max |ds|', float((j.live_s - j.s).abs().max()),
      'cut live', j.live_cut.median(), 'cut wf', S.cut.iloc[0], 'same pick', ((j.live_s >= j.live_cut) == (j.s >= j.cut)).mean(), 'wf picks', int((j.s >= j.cut).sum()), 'live want', int(j.want.sum()))
