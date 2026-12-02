"""Chart: cumulative SOL, current exits vs the best options and Aiden's wide exits (seed mean, SIMULATED)."""
import csv, datetime as dt, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as md
O = '/root/aiden-bot/research/exits'
rows = list(csv.DictReader(open(f'{O}/cum_hourly.csv')))
t = [dt.datetime.fromtimestamp(int(r['h']), dt.UTC) for r in rows]
G = {}
for r in csv.DictReader(open(f'{O}/grid.csv')):
    if r['fill'] == 'slot' and r['cap'] == 'False': G[r['name']] = r
def lab(n, now=False):
    g = G[n]; return (f"{n.replace(' 120s', ' 2 min').replace(' 300s', ' 5 min').replace(' 600s', ' 10 min')}{' (NOW)' if now else ''}: "
                      f"TEST {float(g['TEST_sol_day']):+.2f}/day DD {float(g['TEST_dd']):+.2f} | TUNE {float(g['TUNE_sol_day']):+.2f}/day DD {float(g['TUNE_dd']):+.2f}")
fig, ax = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
P1 = [('TP+30 SL-20 120s', 'black'), ('TP+30 SL-20 300s', 'tab:blue'), ('TP+30 SL-20 600s', 'tab:green'), ('TP+30 SL-30 300s', 'tab:orange')]
P2 = [('TP+30 SL-20 120s', 'black'), ('TP+30 SL-60 120s', 'tab:purple'), ('TP+50 SL-20 120s', 'tab:orange'), ('TP+100 SL-20 120s', 'tab:red'), ('TP+100 SL-60 120s', 'firebrick')]
for a, PP, title in ((ax[0], P1, 'Best options (all keep TP +30%; only the time limit / stop changes)'),
                     (ax[1], PP2 if (PP2 := P2) else P2, "Aiden's wider limits: stop -60%, take profit +50 / +100%")):
    for n, c in PP:
        a.plot(t, [float(r[n]) for r in rows], color=c, lw=2.4 if n == 'TP+30 SL-20 120s' else 1.6, label=lab(n, n == 'TP+30 SL-20 120s'))
    a.axvspan(dt.datetime(2026, 11, 17, tzinfo=dt.UTC), t[-1], color='0.92', zorder=0)
    a.text(dt.datetime(2026, 11, 17, 6, tzinfo=dt.UTC), a.get_ylim()[1] * 0.92 if a.get_ylim()[1] > 0 else 0, 'TEST', color='0.4')
    a.axhline(0, color='0.6', lw=0.8); a.set_ylabel('cumulative SOL (4-seed mean)'); a.set_title(title, fontsize=11); a.legend(fontsize=8.5, loc='upper left')
    a.grid(alpha=0.3)
ax[1].xaxis.set_major_locator(md.DayLocator(interval=2)); ax[1].xaxis.set_major_formatter(md.DateFormatter('%d %b'))
fig.suptitle('SIMULATED exits on F1 picks, tiers sizing (0.02/0.04/0.085 SOL), 30 Oct-25 Nov, sale at the trigger slot end', fontsize=12)
fig.tight_layout(); fig.savefig('/root/.hermes/cache/scratch/clf/pnl_exits.png', dpi=110); fig.savefig(f'{O}/pnl_exits.png', dpi=110); print('saved')
