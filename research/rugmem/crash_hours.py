# How does each option do in CRASH conditions (crash30 at decision >= 5.4% / >= 8%), Oct 30 - Nov 22, 4 seeds?
import pandas as pd, numpy as np
P = pd.read_parquet('/root/aiden-bot/research/rugmem/picks_all.parquet')
F = pd.read_parquet('/root/aiden-bot/research/rugmem/feats.parquet', columns=['mint', 'crash30'])
P = P.merge(F.drop_duplicates('mint'), on='mint', how='left')
P['sol'] = 0.05 * (P.ret + 0.006) - 0.0006
P['hour'] = (P.ts // 3600).astype(int)
opts = ['base', 'base+C10', 'base +pause', 'base+C10 +pause', 'F1', 'F1+C10', 'F1+C10 +pause']
print('share of all picks (base) in crash30 >= 5.4%:', round((P[P.option == 'base'].crash30 >= 0.054).mean() * 100, 1), '%; >= 8%:', round((P[P.option == 'base'].crash30 >= 0.08).mean() * 100, 1), '%')
for lo, lab in ((0.054, 'crash30 >= 5.4% (pause level)'), (0.08, 'crash30 >= 8% (like today 14:27-17:50 ET)')):
    print(f'\n== picks made while {lab}')
    print(f"{'option':18s} {'buys/seed':>9s} {'SOL':>7s} {'per buy':>8s} {'rug%':>5s} {'worst crash hour':>16s}")
    for o in opts:
        d = P[(P.option == o) & (P.crash30 >= lo)]
        if not len(d):
            print(f'{o:18s} {"0":>9s}'); continue
        per = d.groupby('seed').agg(n=('sol', 'size'), s=('sol', 'sum'))
        hr = d.groupby(['seed', 'hour']).sol.sum().groupby('seed').min()
        print(f"{o:18s} {per.n.mean():9.0f} {per.s.mean():+7.3f} {per.s.mean()/per.n.mean()/0.05*100:+7.1f}% {(d.ret < -0.4).mean()*100:5.0f} {hr.mean():+16.3f}")
# hours with the most crash buys for base: top 5 and what each option did there
b = P[(P.option == 'base') & (P.seed == 1) & (P.crash30 >= 0.08)]
top = b.groupby('hour').sol.sum().sort_values().head(5).index
print('\n== the 5 worst crash hours for fp (seed 1), SOL per option (mean of seeds)')
for h in top:
    et = pd.Timestamp(h * 3600, unit='s', tz='UTC').tz_convert('America/New_York').strftime('%b %d %H:00 ET')
    row = {o: P[(P.option == o) & (P.hour == h)].groupby('seed').sol.sum().reindex([1, 2, 3, 4]).fillna(0).mean() for o in opts}
    print(et, ' '.join(f'{o} {v:+.3f}' for o, v in row.items()))
