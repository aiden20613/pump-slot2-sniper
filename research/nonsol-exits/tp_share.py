"""How many coins reach the +30% take profit (live rule: entry end of slot 2, +30% / -20% / 120 s), SOL vs non-SOL."""
import pandas as pd
T = pd.read_parquet('/root/aiden-bot/research/nonsol-exits/table.parquet',
                    columns=['ret', 'why', 'secs', 'gap', 'day', 'recreated', 'nonsol', 'qgroup', 'established'])
ok = (~T.recreated.astype(bool)) & (~T.gap.fillna(False).astype(bool)) & T.ret.notna()
T = T[ok]
T['grp'] = T.qgroup.where(T.nonsol, 'SOL')
def s(x):
    tp = x.why == 'take profit'
    return pd.Series({'coins/day': len(x) / x.day.nunique(), 'TP +30% %': tp.mean() * 100,
                      'stop -20% %': (x.why == 'stop loss').mean() * 100, 'time limit %': (x.why == 'time limit').mean() * 100,
                      'crash<-40% %': (x.ret < -.4).mean() * 100, 'TP median secs': x.secs[tp].median(), 'avg ret %': x.ret.mean() * 100})
pd.set_option('display.width', 200)
print('ALL', T.day.min(), '..', T.day.max())
print(pd.concat({'SOL': s(T[~T.nonsol]), 'non-SOL all': s(T[T.nonsol]), 'non-SOL established': s(T[T.nonsol & T.established])}, axis=1).round(2).to_string())
print(T.groupby('grp').apply(s).round(2).sort_values('coins/day', ascending=False).to_string())
T['wk'] = pd.to_datetime(T.day).dt.to_period('W').dt.start_time.dt.strftime('%m-%d')
print('\nTP share by week (%)')
print(T.assign(tp=(T.why == 'take profit') * 100).groupby(['wk', 'nonsol']).tp.mean().unstack().round(2).to_string())
