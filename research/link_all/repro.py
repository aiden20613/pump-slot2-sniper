"""baseline reproduction check: our rebuilt scores vs the stored walk-forward scores on the spot-check days."""
import os, glob, numpy as np, pandas as pd
R = '/root/aiden-bot/research'; C = f'{R}/link_all/cache/scores'
out = []
for f in sorted(glob.glob(f'{C}/V_BASE_s*_*.parquet')):
    k, d = f.split('_s')[-1][:-8].split('_')
    g = f'{R}/facgate/cache/scores/ALL_s{k}_{d}.parquet'
    if not os.path.exists(g) or d >= '2026-12-04': continue
    a = pd.read_parquet(f); b = pd.read_parquet(g)
    m = a.merge(b, on=['mint', 'which'], suffixes=('', '_o'))
    out.append(f'V1F BASE s{k} {d}: rows {len(a)}/{len(b)} matched {len(m)}, max |diff| {np.abs(m.s - m.s_o).max():.2e}')
for f in sorted(glob.glob(f'{C}/P_*_s*_*.parquet')):
    var = os.path.basename(f)[2:].rsplit('_s', 1)[0]
    if '+' in var: continue
    k, d = f.split('_s')[-1][:-8].split('_')
    if d > '2026-12-02': continue
    if var == 'ens':
        g = (f'{R}/stackfp/cache/scores/ens_s{k}_{d}.parquet' if d <= '2026-11-29' else
             f'{R}/diversify/cache/scores/ens_s{k}_{d}.parquet' if d <= '2026-12-01' else f'{R}/paper1/cache/scores/ens_s{k}_{d}.parquet')
    else: g = f'{R}/paper1/cache/scores/{var}_s{k}_{d}.parquet'
    a = pd.read_parquet(f); b = pd.read_parquet(g)
    m = a.merge(b, on='mint', suffixes=('', '_o'))
    ds = np.nanmax(np.abs(m.s - m.s_o)); dc = max(abs(a.cut.iloc[0] - b.cut.iloc[0]), abs(a.cut99.iloc[0] - b.cut99.iloc[0]))
    out.append(f'paper {var} s{k} {d}: rows {len(a)}/{len(b)} matched {len(m)}, max |diff| score {ds:.2e} cut {dc:.2e}')
txt = '\n'.join(out); print(txt); open(f'{R}/link_all/repro_check.txt', 'w').write(txt + '\n')
