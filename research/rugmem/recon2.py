# Redo the Nov 21-22 reconciliation correctly: same fixed cost for both sides, compare price results only.
import json, pandas as pd
rows = {r['m']: r for r in json.load(open('/root/aiden-bot/research/rugmem/exec_gap_rows.json'))}
P = pd.read_parquet('/root/aiden-bot/research/rugmem/picks_all.parquet')
B = P[(P.option == 'base') & (P.seed == 1)].copy()
B['d'] = pd.to_datetime(B.ts - 6 * 3600, unit='s').dt.strftime('%m-%d')
B = B[B.d.isin(['11-21', '11-22'])]
sh = B[B.mint.isin(rows)]
S = 0.05
bt = (S * (sh.ret + 0.006) - 0.0006).sum()
lv_same_cost = sum(S * rows[m]['g_live'] - 0.0006 for m in sh.mint)
pp = sum(S * rows[m]['g_pap'] - 0.0006 for m in sh.mint)
lv_real_cost = sum(S * rows[m]['g_live'] - rows[m]['fixed_l'] for m in sh.mint)
print(f'shared coins {len(sh)}')
print(f'backtest (parquet ret)            {bt:+.3f}')
print(f'paper bot record, same coins       {pp:+.3f}')
print(f'live prices, same 0.0006 cost      {lv_same_cost:+.3f}')
print(f'live prices, its real fixed costs  {lv_real_cost:+.3f}')
d = sh.assign(pr=[rows[m]['ret_p'] for m in sh.mint])
print('parquet ret vs paper ret: mean diff', round((d.ret - d.pr).mean() * 100, 3), 'pts; |diff|>1pt:', int(((d.ret - d.pr).abs() > 0.01).sum()))
big = sorted(((S * (rows[m]['g_live'] - rows[m]['g_pap']), rows[m]['name'], rows[m]['why_p'], rows[m]['why_l'], rows[m]['ret_p'], rows[m]['ret_l']) for m in sh.mint))[:5]
for b in big: print('  biggest live-vs-paper price losses:', f'{b[0]:+.4f}', b[1:])
