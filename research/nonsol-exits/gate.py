"""GATE: simulated +30/-20/120 s (sim.py, from the engine's dumped paths) vs the engine's stored ret, per day.
Compared against (1) table.parquet ret of this study's replay, (2) research/nonsol-live/table.parquet ret (the earlier
replay, days <= 11-24). Non-SOL launches (all copies in (1) via the dumped ret_eng; first copies for the table joins);
SOL launches reported for information. -> gate.csv, gate_mismatch.csv, gate.txt"""
import glob, numpy as np, pandas as pd
R = '/root/aiden-bot/research/nonsol-exits'
S = pd.concat([pd.read_parquet(f, columns=['mint', 't0', 'ntr', 'nlate', 'ret_eng', 'why_eng', 'gap', 'ret_tp30_sl20_120', 'why_tp30_sl20_120',
                                           'secs_tp30_sl20_120']).assign(day=f[-18:-8]) for f in sorted(glob.glob(f'{R}/sim/*.parquet'))])
S = S[(S.day >= '2026-10-09') & (S.day <= '2026-11-29')]
S1 = S.drop_duplicates(['mint', 't0'], keep='first').rename(columns={'t0': 'ts'})
T = pd.read_parquet(f'{R}/table.parquet', columns=['mint', 'ts', 'day', 'ret', 'why', 'secs', 'gap', 'nonsol', 'recreated'])
T = T[~T.recreated]
T = T.merge(S1[['mint', 'ts', 'ret_tp30_sl20_120', 'why_tp30_sl20_120', 'secs_tp30_sl20_120', 'ret_eng']], on=['mint', 'ts'], how='left').set_index('mint')
O = pd.read_parquet('/root/aiden-bot/research/nonsol-live/table.parquet', columns=['mint', 'ret', 'nonsol', 'recreated'])
O = O[~O.recreated].set_index('mint')
out = []
def cmp(a, b):
    d = (a - b).abs(); ok = a.notna() & b.notna()
    return dict(n=int(ok.sum()), exact=float((d[ok] == 0).mean()), lt1e9=float((d[ok] < 1e-9).mean()), gt1pt=int((d[ok] > 0.01).sum()),
                both_nan=int((a.isna() & b.isna()).sum()), one_nan=int((a.isna() ^ b.isna()).sum()))
J = T
lines = []
for grp, m in (('non-SOL', J.nonsol), ('SOL', ~J.nonsol)):
    x = J[m]
    c = cmp(x.ret_tp30_sl20_120, x.ret); lines.append(f'{grp}: sim +30/-20/120 vs table.parquet ret (first copies, 10-09..11-29): {c}')
    c = cmp(x.ret_eng, x.ret); lines.append(f'{grp}: dumped engine ret vs table.parquet ret: {c}')
    for d, g in x.groupby('day'):
        out.append(dict(group=grp, day=d, **cmp(g.ret_tp30_sl20_120, g.ret)))
    if grp == 'non-SOL':
        mm = x[(x.ret_tp30_sl20_120 - x.ret).abs().fillna(9) > 1e-9]
        mm.to_csv(f'{R}/gate_mismatch.csv')
        lines.append(f'non-SOL mismatches (|diff| > 1e-9 or missing): {len(mm)} of {len(x)} = {len(mm)/len(x)*100:.4f}%; '
                     f'missing path {int(mm.ret_tp30_sl20_120.isna().sum())}, table ret NaN {int(mm.ret.isna().sum())}')
        if len(mm): lines.append(mm.head(20)[['day', 'ret', 'ret_tp30_sl20_120', 'why', 'why_tp30_sl20_120', 'gap']].to_string())
        wy = x.why.map({'take profit': 0, 'stop loss': 1, 'time limit': 2})
        lines.append(f'non-SOL why equal {float((wy == x.why_tp30_sl20_120).mean()):.6f}, secs equal {float((x.secs == x.secs_tp30_sl20_120).mean()):.6f}')
JO = O.join(T[['ret', 'ret_tp30_sl20_120']].rename(columns={'ret': 'ret_new'}), how='left')
for grp, m in (('non-SOL', JO.nonsol), ('SOL', ~JO.nonsol)):
    x = JO[m]
    lines.append(f'{grp}: nonsol-live (old replay) table ret vs this replay table ret: {cmp(x.ret_new, x.ret)}')
    lines.append(f'{grp}: nonsol-live (old replay) table ret vs sim +30/-20/120: {cmp(x.ret_tp30_sl20_120, x.ret)}')
G = pd.DataFrame(out); G.to_csv(f'{R}/gate.csv', index=False)
lines.append('worst days (non-SOL exact share): ' + G[G.group == 'non-SOL'].nsmallest(5, 'exact')[['day', 'n', 'exact', 'gt1pt']].to_string(index=False))
lines.append(f'missing path = re-created mint whose first copy\'s path was replaced by the re-creation (side table keyed by mint): those fall back to the stored ret')
lines.append(f'late trades in the dumped paths (arrived after the 150 s finalize; only ts - t0 > 150 kept): launches with any {float((S.nlate > 0).mean()):.4f}')
txt = '\n'.join(lines); print(txt); open(f'{R}/gate.txt', 'w').write(txt + '\n')
