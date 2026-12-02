"""INTERIM (1 seed, unconfirmed): variant B seed 11, retrained exits vs old picks (current model's picks), q98/q99/q99.8.
-> interim_B_s11.txt"""
import glob, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, '/root/aiden-bot/research/nonsol-exits')
from sim import LABEL
R = '/root/aiden-bot/research/nonsol-exits'
ALLD = pd.date_range('2026-10-30', '2026-11-29').strftime('%Y-%m-%d').tolist()
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-24'), 'EXT': ('2026-11-25', '2026-11-29')}
RET = ['tp30_sl20_300', 'tp50_sl30_300', 'tp100_sl60_120', 'tp100_sl60_300', 'tp30_sl20_30', 'tp30_sl20_60', 'tp20_sl20_120']
T = pd.read_parquet(f'{R}/table.parquet', columns=['mint', 'ts', 'day', 'ret', 'established', 'nonsol', 'recreated'])
nc = T.mint.value_counts()
T = T[~T.recreated & T.nonsol]
S = pd.concat([pd.read_parquet(f, columns=['mint', 't0'] + [f'ret_{r}' for r in RET]) for f in sorted(glob.glob(f'{R}/sim/*.parquet'))])
S = S.drop_duplicates(['mint', 't0']).rename(columns={'t0': 'ts'})
T = T.merge(S, on=['mint', 'ts'], how='left').set_index('mint')
T.loc[T.index.map(nc).to_numpy() > 1, [f'ret_{r}' for r in RET]] = np.nan
for r in RET: T[f'ret_{r}'] = T[f'ret_{r}'].fillna(T.ret)
T['ret_tp30_sl20_120'] = T.ret
def sc(rule):
    return pd.concat([pd.read_parquet(f'{R}/scores/{rule}/B_s11_{d}.parquet') for d in ALLD], ignore_index=True)
def st(P, rule, a, b):
    P = P[(P.day >= a) & (P.day <= b)]; nd = len([d for d in ALLD if a <= d <= b])
    J = T.loc[P.mint]; r = J[f'ret_{rule}'].to_numpy(); o = np.argsort(J.ts.to_numpy(), kind='stable'); r = r[o]
    s = 0.05 * (r + 0.006) - 0.00066; y = np.cumsum(s)
    dd = min(0.0, (y - np.maximum.accumulate(np.r_[0, y])[1:]).min()) if len(y) else 0.0
    return f'{s.sum()/nd:+7.3f} {dd:+5.2f} {r.mean()*100 if len(r) else np.nan:+5.1f} {len(r)/nd:4.0f} {(r < -0.4).mean()*100 if len(r) else np.nan:4.1f}'
base = sc('BASE')
out = ['INTERIM - 1 SEED (B, seed 11), UNCONFIRMED. Non-SOL, established quotes, 0.05 SOL/buy, swap cost 0. SIMULATED (paper).',
       'Per period: SOL/day, max DD (SOL), %/buy, buys/day, crash% (ret < -40%). TUNE 10-30..11-16, TEST 11-17..11-24, EXT 11-25..11-29.',
       "'retrained' = model retrained on that exit's own ret; 'old picks' = current model's picks under that exit."]
for q, cn in (('q98', 'cut98'), ('q99', 'cut99'), ('q99.8', 'cut998')):
    out.append(f'\n== B {q}')
    out.append(f"{'exit':28s} | {'TUNE: SOL/d    DD   %/b  b/d  cr%':36s} | {'TEST: SOL/d    DD   %/b  b/d  cr%':36s} | {'EXT: SOL/d    DD   %/b  b/d  cr%':36s}")
    def pk(x): x = x[x.s >= x[cn]]; return x[T.established.reindex(x.mint).to_numpy(bool)]
    B0 = pk(base)
    out.append(f"{'+30/-20/2m (now)':28s} | " + ' | '.join(f'{st(B0, "tp30_sl20_120", a, b):36s}' for a, b in PER.values()))
    for r in RET:
        P = pk(sc(r))
        out.append(f"{LABEL[r] + ' retrained':28s} | " + ' | '.join(f'{st(P, r, a, b):36s}' for a, b in PER.values()))
        out.append(f"{'   old picks':28s} | " + ' | '.join(f'{st(B0, r, a, b):36s}' for a, b in PER.values()))
txt = '\n'.join(out); print(txt); open(f'{R}/interim_B_s11.txt', 'w').write(txt + '\n')
