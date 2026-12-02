"""Upper bound for a rug/factory veto on NON-SOL picks: what if every crash pick (ret < -40%) were skipped perfectly?
Walk-forward picks of research/nonsol-exits, current exit (+30/-20/120 s, src=fixed rule tp30_sl20_120), B/C x q98/q99/q99.8,
all seeds available. Same view for SOL F1 picks if available."""
import pandas as pd
R = '/root/aiden-bot/research/nonsol-exits'
P = pd.read_parquet(f'{R}/picks.parquet')
P = P[(P.src == 'fixed') & (P.rule == 'tp30_sl20_120')]
def sol05(r): return 0.05 * (r + 0.006) - 0.0006 - 0.00006
PER = {'TUNE 10-30..11-16': ('2026-10-30', '2026-11-16'), 'TEST+EXT 11-17..11-29': ('2026-11-17', '2026-11-29')}
rows = []
for (v, q), x in P.groupby(['variant', 'q']):
    for per, (a, b) in PER.items():
        y = x[(x.day >= a) & (x.day <= b)]; nd = pd.date_range(a, b).size * y.seed.nunique()
        cr = y.ret < -0.4
        rows.append(dict(option=f'{v} {q}', period=per, seeds=y.seed.nunique(), buys_day=len(y) / nd, pct_buy=y.ret.mean() * 100,
                         sol_day=sol05(y.ret).sum() / nd, crash_pct=cr.mean() * 100, crash_avg_ret=y.ret[cr].mean() * 100,
                         crash_loss_sol_day=sol05(y.ret[cr]).sum() / nd, pct_buy_no_crash=y.ret[~cr].mean() * 100,
                         sol_day_no_crash=sol05(y.ret[~cr]).sum() / nd))
pd.set_option('display.width', 250)
print(pd.DataFrame(rows).round(3).to_string(index=False))
