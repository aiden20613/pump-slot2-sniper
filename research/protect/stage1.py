"""Interim STAGE_1: A1 + recorder signals (B) on the recorder window, before the detector extension."""
import pandas as pd, numpy as np
O = '/root/aiden-bot/research/protect'; P = '/root/.hermes/cache/scratch/protect'
M = pd.read_csv(f'{O}/methods.csv')
keep = M[~M.method.str.startswith('A2')]
keep = keep[~((keep.skip == 0) & (keep.sold == 0) & ~keep.method.str.startswith('ACTUAL'))]
keep = keep.sort_values(['dd', 'net'], ascending=[False, False])
L = ['STAGE 1 (interim, 30 Nov ~13:20 UTC): A1 + recorder signals on REAL live trades of the recorder window (28 Nov 06:56 -> 30 Nov 12:57 UTC, 536 trades).',
     'A2 (factory detector) still rebuilding (scratch/factory was pruned mid-run; re-extracting all relay files) -> final report.',
     'Not causal = the recorder got the data only AFTER our buy (funding trace done ~0.73 s, moves ~1.2 s vs buy sent ~0.35 s): shown as an upper bound only.',
     'method | net SOL | saved | max DD | skipped (F/O/W) | sold early | TUNE 28-29 / TEST 30 Nov net/DD', '']
for r in keep.itertuples():
    L.append(f'{r.method[:70]:70s} {r.net:+.3f} {r.saved:+.3f} {r.dd:+.3f} | skip {r.skip} ({r.skip_frug}F {r.skip_orug}O {r.skip_win}W) sold {r.sold} | {r.tune_net:+.3f}/{r.tune_dd:+.3f} {r.test_net:+.3f}/{r.test_dd:+.3f}')
txt = open(f'{O}/report_full.txt').read()
L += ['', txt[txt.index('WHOLE LIVE'):txt.index('SIGNALS')]]
open(f'{P}/STAGE_1.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[:12]))
