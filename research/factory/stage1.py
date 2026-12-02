"""STAGE_1: labels per day (+ multi-wallet-tx 'machine signature' share, factory share of F1 picks seed 1-4) + detector AUC table."""
import os, glob, numpy as np, pandas as pd
F = '/root/.hermes/cache/scratch/factory'; O = '/root/aiden-bot/research/factory'; RW = '/root/aiden-bot/research/rugwave/scores'
Lb = pd.read_parquet(f'{F}/labels.parquet', columns=['mint', 'day', 'lab', 'type', 'rug'])
Tr = pd.read_parquet(f'{F}/traces.parquet', columns=['mint', 'c_multi_te_share'])
X = Lb.merge(Tr, on='mint', how='left'); X['multi'] = X.c_multi_te_share >= 0.5
P = pd.read_csv(f'{O}/labels_per_day.csv').set_index('day')
fr = X[X.lab == 'factory']
P['fac_multi_share'] = fr.groupby('day').multi.mean().round(2)
P['nonfac_multi_rugshare'] = X[X.multi].groupby('day').apply(lambda g: (g.lab == 'factory').mean()).round(2)
DAYS = pd.date_range('2026-10-30', '2026-11-28').strftime('%Y-%m-%d').tolist()
pk = []
for s in (1, 2, 3, 4):
    for d in DAYS:
        f = f'{RW}/F1_s{s}_{d}.parquet' if d <= '2026-11-25' else f'{F}/scores/F1_s{s}_{d}.parquet'
        q = pd.read_parquet(f); pk.append(q[q.s >= q.cut][['mint', 'day']].assign(seed=s))
pk = pd.concat(pk).merge(Lb[['mint', 'lab']], on='mint', how='left')
P['picks_fac_share'] = pk.groupby('day').apply(lambda g: (g.lab == 'factory').mean()).round(3)
P['picks_rug_share'] = pk.groupby('day').apply(lambda g: (g.lab != 'not_rug').mean()).round(3)
out = ['STAGE 1 - FACTORY LABELS (study type rules on the relay; hindsight, labels only) + detector AUC',
       'Study-window check 26 Nov 12:00 -> 27 Nov 12:00: ours rugs 806, F1 345, F2 284, S 88, D 74, O 15 = study exactly.',
       'Columns: factory = F1+F2 rugs; fac_share_rugs = factory / all rugs; fac_per_1k launches; fac_multi_share = share of factory rugs with',
       'multi-wallet buy txs (>= 50% of slot 0-1 SOL in txs with >= 2 TradeEvents); picks_fac_share = factory share of F1 top-2% picks (4 seeds).',
       P[['launches', 'rugs', 'F1', 'F2', 'factory', 'fac_share_rugs', 'fac_per_1k', 'fac_multi_share', 'picks_fac_share', 'picks_rug_share']].to_string()]
if os.path.exists(f'{O}/auc.txt'): out += ['', 'AUC (target factory rug; mean over 4 seeds, auc_min = worst seed; auc_f1 = low F1 score as the detector):', open(f'{O}/auc.txt').read()]
txt = '\n'.join(out); open(f'{F}/STAGE_1.txt', 'w').write(txt + '\n'); open(f'{O}/STAGE_1.txt', 'w').write(txt + '\n'); print(txt)
