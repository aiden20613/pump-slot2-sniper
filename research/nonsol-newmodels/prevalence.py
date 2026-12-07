"""Factory prevalence per day: SOL vs non-SOL (our labels.py on the shared universe; rug = ret < -0.4, factory = study types F1/F2)
+ gate hit rates (gfeat signs, detectors) -> prevalence.csv, prevalence.txt"""
import numpy as np, pandas as pd
NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'
L = pd.read_parquet(f'{C}/labels.parquet', columns=['mint', 'day', 'rug', 'fac', 'type'])
T = pd.read_parquet(f'{C}/targets.parquet', columns=['mint', 'nonsol'])
L = L.merge(T, on='mint')
G = pd.read_parquet(f'{C}/gfeat.parquet')
for s in ('S', 'N', 'P'):
    try:
        d = pd.read_parquet(f'{C}/det_{s}_DET.parquet', columns=['mint', 'p']).drop_duplicates('mint').set_index('mint').p; G[f'dp_{s}'] = G.mint.map(d)
    except Exception: pass
out = []
for (day, ns), g in L.groupby(['day', 'nonsol']):
    out.append(dict(day=day, nonsol=ns, launches=len(g), rugs=int(g.rug.sum()), factory=int((g.fac == 1).sum()),
                    fac_per_1k=1000 * (g.fac == 1).mean(), fac_share_rugs=(g.fac == 1).sum() / max(g.rug.sum(), 1)))
D = pd.DataFrame(out)
W = D.pivot_table(index='day', columns='nonsol', values=['launches', 'factory', 'fac_per_1k', 'fac_share_rugs'])
W.columns = [f'{a}_{"NS" if b else "SOL"}' for a, b in W.columns]
W.round(3).to_csv(f'{NM}/prevalence.csv')
lines = ['FACTORY PREVALENCE (rug-label factory = rug with coordinated crew dump, research/factory labels.py rules) per day, SOL vs non-SOL',
         W[['launches_SOL', 'factory_SOL', 'fac_per_1k_SOL', 'launches_NS', 'factory_NS', 'fac_per_1k_NS', 'fac_share_rugs_SOL', 'fac_share_rugs_NS']].round(2).to_string()]
G['per'] = np.where(G.day < '2026-10-30', 'pre', np.where(G.day <= '2026-11-16', 'TUNE', np.where(G.day <= '2026-11-24', 'TEST', 'EXT')))
rows = []
for (per, ns), g in G[G.per != 'pre'].groupby(['per', 'nonsol']):
    r = dict(per=per, nonsol=ns, n=len(g), fac=100 * (g.fac == 1).mean(), broad=100 * (g.broad == 1).mean(), rug=100 * (g.ret < -0.4).mean(),
             trapT=100 * g.trapT.mean(), mb50=100 * (g.mb >= 0.5).mean(), ovr1h3=100 * (g.ovr1h >= 3).mean(), nm6h10=100 * (g.nm6h >= 10).mean())
    for s in ('S', 'N', 'P'):
        if f'dp_{s}' in g: r[f'DP20_{s}'] = 100 * (g[f'dp_{s}'] >= 0.2).mean()
    if 'dp_S' in g:
        gm3 = (g.dp_S >= 0.2) | (g.mb >= 0.5) | g.trapT; r['M3_S'] = 100 * gm3.mean()
        r['G5_S'] = 100 * (gm3 | (g.ovr1h >= 3) | (g.nm6h >= 10)).mean()
        f = g.fac == 1
        r['M3_S_catches_fac'] = 100 * gm3[f].mean() if f.any() else np.nan
    rows.append(r)
lines += ['', 'GATE HIT RATES (% of launches; established or not) and factory label share by period', pd.DataFrame(rows).round(2).to_string(index=False)]
open(f'{NM}/prevalence.txt', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
