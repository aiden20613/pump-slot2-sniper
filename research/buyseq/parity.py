"""parity of the k=1 label (buy at slot 2) vs stored ret (facgate gfeat ret = learner tables / paper outcomes).
usage: parity.py [DAY ...]  (default: all built days) -> prints and writes cache/parity.csv"""
import sys, glob, os, numpy as np, pandas as pd
S = '/root/aiden-bot/research/buyseq/cache'
T = pd.read_parquet(f'{S}/targets.parquet')
days = sys.argv[1:] or sorted(os.path.basename(f)[:10] for f in glob.glob(f'{S}/par/*.parquet'))
rows = []
for day in days:
    P = pd.read_parquet(f'{S}/par/{day}.parquet').merge(T, on='mid')
    Td = T[T.day == day]
    d = (P.ret1 - P.ret).abs()
    R = pd.read_parquet(f'{S}/days/{day}.parquet', columns=['mid', 'k', 'ret', 'dev_buy'])
    r1 = R[R.k == 1].merge(T[['mid', 'ret']], on='mid', suffixes=('', '_s'))
    d1 = (r1.ret - r1.ret_s).abs()
    act = P[P.ntr >= 3]; da = (act.ret1 - act.ret).abs()
    rows.append(dict(day=day, launches=len(Td), with_trades=len(P), rows_launches=R.mid.nunique(), rows=len(R),
                     all_1e3=(d < 1e-3).mean(), all_1e2=(d < 1e-2).mean(), act3_1e3=(da < 1e-3).mean(),
                     k1rows_1e3=(d1 < 1e-3).mean(), k1rows_1e2=(d1 < 1e-2).mean(), dev_buy_pos=(R[R.k == 1].dev_buy > 0).mean()))
O = pd.DataFrame(rows); pd.set_option('display.width', 250)
print(O.round(4).to_string(index=False))
if len(sys.argv) == 1: O.to_csv(f'{S}/parity.csv', index=False)
if len(days) == 1:
    print(P[d >= 1e-3][['ret', 'ret1', 'ntr', 'why1', 'secs', 'xsecs1']].head(12).to_string())
