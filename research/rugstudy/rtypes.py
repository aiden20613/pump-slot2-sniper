"""Rule-based rug types from relay behaviour (hindsight), counts per half-day, share of rugs / live losses, examples with timelines.
-> scratch/rugstudy/types.parquet, types.txt"""
import pandas as pd, numpy as np, sys
pd.set_option('display.width', 250)
S = '/root/.hermes/cache/scratch/rugstudy'
D = pd.read_parquet(f'{S}/beh.parquet')
def typ(r):
    cr = r.h_crash_share_creator if r.h_crash_share_creator == r.h_crash_share_creator else 0
    b = r.h_crash_share_b01 if r.h_crash_share_b01 == r.h_crash_share_b01 else 0
    u = r.h_crash_share_unbought if r.h_crash_share_unbought == r.h_crash_share_unbought else 0
    lt = (r.h_crash_share_late or 0) + (r.h_crash_share_b2 or 0)
    if u >= 0.5: return 'T transfer-dump'
    if cr >= 0.5: return 'D dev-dump'
    if b >= 0.5: return 'B early-buyer dump'
    if lt >= 0.5: return 'L late-buyer exit'
    return 'M mixed crew'
D['type'] = None
R = D[D.rug].copy()
R['type'] = R.apply(typ, axis=1)
R['bait'] = R.h_peak_before_stop_x >= 1.15
R['speed'] = pd.cut(R.h_t_stop, [-1, 2, 10, 30, 121], labels=['<=2s', '2-10s', '10-30s', '>30s'])
R['half'] = np.where(R.ts < 1795737600, '26 12-24h', '27 00-12h')
R[['mint', 'type', 'bait', 'speed', 'half']].to_parquet(f'{S}/types.parquet')
out = []
def p(*a): out.append(' '.join(str(x) for x in a))
n = len(R)
tab = R.groupby('type').agg(n=('mint', 'size'), busy=('top10', 'sum'), top2=('top2', 'sum'), live_tr=('live_n', 'sum'), live_sol=('live_net', 'sum'),
                            t_stop_med=('h_t_stop', 'median'), sellers_med=('h_crash_n_sellers', 'median'), dev_med=('dev_sol', 'median'),
                            sol_in_med=('s_rsr_sol', 'median'), buyers01_med=('n_buyers01', 'median'), bait_share=('bait', 'mean'),
                            unb_sellers_med=('h_n_unbought_sellers', 'median'), end_x_med=('h_stop_slot_end_x', 'median'))
tab['share'] = tab.n / n
tab['live_share'] = tab.live_tr / tab.live_tr.sum()
p(tab.round(2).to_string())
p(pd.crosstab(R.type, R.half).to_string())
p(pd.crosstab(R.type, R.speed).to_string())
p('all rugs', n, 'live rug trades', int(R.live_n.sum()), 'live rug SOL', round(R.live_net.sum(), 3))
open(f'{S}/types.txt', 'w').write('\n'.join(out)); print('\n'.join(out))
