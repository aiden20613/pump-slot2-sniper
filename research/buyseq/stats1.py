"""Stage-1 facts: dataset size, parity totals, label by k (all rows): mean ret, mean entry price vs slot-2 price, rug share, rows.
-> stage1_stats.txt"""
import glob, os, numpy as np, pandas as pd
R = '/root/aiden-bot/research/buyseq'; S = f'{R}/cache'
P = pd.read_csv(f'{S}/parity.csv')
tot = {c: P[c].sum() for c in ('launches', 'with_trades', 'rows_launches', 'rows')}
w = lambda c, n: (P[c] * P[n]).sum() / P[n].sum()
out = [f"days {P.day.min()} .. {P.day.max()} ({len(P)}), launches {tot['launches']}, with recorded trades {tot['with_trades']}, "
       f"with rows (>= 2 trades by slot 25) {tot['rows_launches']}, rows {tot['rows']}",
       f"parity k=1 label vs stored ret (|diff| < 0.001): launches with rows {100*w('k1rows_1e3','rows_launches'):.2f}% "
       f"(worst day {100*P.k1rows_1e3.min():.2f}%), all launches with trades {100*w('all_1e3','with_trades'):.2f}%, launches with >= 3 trades {100*w('act3_1e3','with_trades'):.2f}%",
       f"size: days/ {sum(os.path.getsize(f) for f in glob.glob(f'{S}/days/*.parquet'))/1e9:.2f} GB, trade streams tr/ "
       f"{sum(os.path.getsize(f) for f in glob.glob(f'{S}/tr/*.parquet'))/1e9:.2f} GB"]
A = pd.concat([pd.read_parquet(f, columns=['k', 'ret', 'pr2', 'why', 'p_p1']) for f in sorted(glob.glob(f'{S}/days/2026-1[12]*.parquet'))
               + sorted(glob.glob(f'{S}/days/2026-10-3*.parquet'))])
A['rug'] = A.ret < -0.4; A['tp'] = A.why == 0
T = A.groupby('k').agg(rows=('ret', 'size'), mean_ret=('ret', 'mean'), entry_vs_slot2=('pr2', 'mean'), entry_vs_slot2_med=('pr2', 'median'),
                       hit30=('tp', 'mean'), rug=('rug', 'mean'))
out.append('ALL rows 30 Oct-4 Dec by decision slot k (buy at slot k+1): rows, mean ret, entry price / slot-2 entry (mean, median), share hitting +30%, rug share')
out.append(T.round(4).to_string())
open(f'{R}/stage1_stats.txt', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
