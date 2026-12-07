import pandas as pd, numpy as np
A = '/root/aiden-bot/pipeline-fac/cache'; B = '/root/aiden-bot/research/fastrug/cache'
for f, key in (('labels.parquet', 'mint'), ('traces.parquet', 'mint'), ('feats2.parquet', 'mint'), ('feats.parquet', 'mint')):
    a = pd.read_parquet(f'{A}/{f}'); b = pd.read_parquet(f'{B}/{f}')
    a = a.drop_duplicates(key).set_index(key); b = b.drop_duplicates(key).set_index(key)
    com = a.index.intersection(b.index)
    bad = []
    for c in a.columns:
        if c not in b.columns: bad.append((c, 'missing')); continue
        x = a.loc[com, c]; y = b.loc[com, c]
        if x.dtype.kind in 'fi' and y.dtype.kind in 'fi':
            eq = (np.isclose(x.astype(float), y.astype(float), equal_nan=True)).mean()
        else:
            eq = ((x.astype(str) == y.astype(str))).mean()
        if eq < 0.9999: bad.append((c, round(eq, 5)))
    print(f, 'rows', len(a), len(b), 'common', len(com), 'cols differing:', bad[:10])
