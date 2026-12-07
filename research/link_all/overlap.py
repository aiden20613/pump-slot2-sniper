"""overlap of bought coins: baseline vs link variant (per seed, then mean): both / only-old / only-new, avg ret and rug%.
usage: python overlap.py -> overlap_v1f.txt (V1F family; picks_v1f_v1f.parquet)"""
import numpy as np, pandas as pd
P = '/root/aiden-bot/research/link_all'
Pk = pd.read_parquet(f'{P}/picks_v1f_v1f.parquet')
out = ['overlap of BOUGHT coins (after max-5 cap), mean over 4 seeds: n/day, avg ret %, rug % (ret<-40%)']
for a, b in [('BASE', 'L'), ('BASE', 'LL'), ('BASE', 'LL@25'), ('BASE@25', 'LL@25')]:
    out.append(f'--- {a} vs {b}')
    for per, nd in [('TUNE', 18), ('TEST', 9), ('NEW', 6), ('D2_6', 5)]:
        rows = []
        for k in sorted(Pk.seed.unique()):
            A = Pk[(Pk['var'] == a) & (Pk.seed == k) & (Pk.per == per)]; B = Pk[(Pk['var'] == b) & (Pk.seed == k) & (Pk.per == per)]
            both = A[A.mint.isin(B.mint)]; oa = A[~A.mint.isin(B.mint)]; ob = B[~B.mint.isin(A.mint)]
            rows.append([len(both) / nd, both.ret.mean() * 100, 100 * (both.ret < -0.4).mean(), len(oa) / nd, oa.ret.mean() * 100,
                         100 * (oa.ret < -0.4).mean(), len(ob) / nd, ob.ret.mean() * 100, 100 * (ob.ret < -0.4).mean()])
        r = np.nanmean(np.array(rows), axis=0)
        out.append(f'{per:5} both {r[0]:4.0f}/d {r[1]:+5.1f}% rug {r[2]:4.1f} | only {a} {r[3]:4.0f}/d {r[4]:+5.1f}% rug {r[5]:4.1f} | '
                   f'only {b} {r[6]:4.0f}/d {r[7]:+5.1f}% rug {r[8]:4.1f}')
txt = '\n'.join(out); open(f'{P}/overlap_v1f.txt', 'w').write(txt + '\n'); print(txt)
