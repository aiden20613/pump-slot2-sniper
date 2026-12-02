"""Stability: per-week rug share (and %/buy) among F1 picks (4 seeds pooled, q98 rule, no cap) with vs without each tell,
plus the same on all busy launches (s_rsr_sol >= 8). -> research/traces/stability.txt"""
import glob, sys, numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/traces')
from wf import S
SEEDS = (1, 2, 3, 4); RW = '/root/aiden-bot/research/rugwave/scores'
DAYS = pd.date_range('2026-10-30', '2026-11-27').strftime('%Y-%m-%d').tolist()
LL = pd.concat([pd.read_parquet(f, columns=['mint', 'ret']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
                if f[-18:-8] >= '2026-10-30']).drop_duplicates('mint').set_index('mint')
def scores(var, seed):
    P = pd.concat([pd.read_parquet(f'{RW}/F1_s{seed}_{d}.parquet' if d <= '2026-11-25' else f'{S}/scores/{var}_s{seed}_{d}.parquet') for d in DAYS])
    P = P[P.s >= P.cut].copy(); P['ret'] = LL.ret.reindex(P.mint).to_numpy(); return P[P.ret.notna()]
O = '/root/aiden-bot/research/traces'
TRc = pd.read_parquet(f'{S}/traces.parquet')
WK = [('30Oct-05Nov', '2026-10-30', '2026-11-05'), ('06-12Nov', '2026-11-06', '2026-11-12'), ('13-17Nov', '2026-11-13', '2026-11-17'),
      ('18-22Nov', '2026-11-18', '2026-11-22'), ('23-27Nov', '2026-11-23', '2026-11-27')]
TELL = {'packed (multi-wallet SOL share >= 0.5)': lambda d: d.c_multi_te_share >= 0.5,
        'no transfer/tip in create tx': lambda d: d.c_no_xfer_create == 1,
        "early wallets' earlier rug share >= 0.2": lambda d: d.c_w_prev_rugshare >= 0.2,
        'create fee >= 0.0001 SOL': lambda d: d.c_fee_sol >= 0.0001,
        'exact 0.01-SOL buys share >= 0.5': lambda d: d.c_b01_round >= 0.5,
        'no compute budget (ATA-first) share >= 0.5': lambda d: d.c_ata_first_share >= 0.5}
P = pd.concat([scores('F1', s).assign(seed=s) for s in SEEDS]).merge(TRc.drop(columns=['day', 'ts']), on='mint', how='left')
out = ['F1 picks (4 seeds pooled), rug share % (n) and %/buy: WITH tell | WITHOUT tell, per week']
for tn, f in TELL.items():
    out.append(f'\n{tn}')
    for wn, a, b in WK:
        K = P[(P.day >= a) & (P.day <= b)]; m = f(K).fillna(False).astype(bool)
        w, o = K[m], K[~m]
        out.append(f'  {wn:12s} with {w.ret.lt(-.4).mean()*100:5.1f}% (n {len(w)/4:5.0f}/seed, {w.ret.mean()*100:+5.1f}%/buy) | '
                   f'without {o.ret.lt(-.4).mean()*100:5.1f}% (n {len(o)/4:5.0f}, {o.ret.mean()*100:+5.1f}%/buy)')
# busy launches market-wide
L = pd.concat([pd.read_parquet(f, columns=['mint', 'ret', 's_rsr_sol', 'gap', 'day']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))],
              ignore_index=True).drop_duplicates('mint')
L = L[(L.s_rsr_sol >= 8) & L.ret.notna()].merge(TRc.drop(columns=['day', 'ts']), on='mint', how='left')
out.append('\n\nALL busy launches (>= 8 SOL in curve at slot 1), rug share % with | without, per week (incl. 9-29 Oct)')
WK2 = [('09-19Oct', '2026-10-09', '2026-10-19'), ('20-29Oct', '2026-10-20', '2026-10-29')] + WK
for tn, f in TELL.items():
    out.append(f'\n{tn}')
    for wn, a, b in WK2:
        K = L[(L.day >= a) & (L.day <= b)]; m = f(K).fillna(False).astype(bool)
        out.append(f'  {wn:12s} with {K[m].ret.lt(-.4).mean()*100:5.1f}% (n {m.sum():6d}) | without {K[~m].ret.lt(-.4).mean()*100:5.1f}% (n {(~m).sum():6d})')
open(f'{O}/stability.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
