"""Chart: cumulative REAL SOL in the recorder window, actual vs best 3 methods (by max DD then net among causal methods).
run with /root/.hermes/venvs/img/bin/python (matplotlib); reads scratch/protect/chart_data.json written by chart_prep.py"""
import json, sys, datetime as dt
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
P = '/root/.hermes/cache/scratch/protect'
D = json.load(open(f'{P}/chart_data.json'))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
cols = ['black', 'tab:blue', 'tab:green', 'tab:orange', 'tab:purple']
x = [dt.datetime.fromtimestamp(t, dt.UTC) for t in D['t']]
for i, s in enumerate(D['series']):
    c = s['cum']; lw = 2.4 if i == 0 else 1.6
    a1.plot(x, c, color=cols[i % len(cols)], lw=lw, label=f"{s['label']}: {c[-1]:+.2f} SOL, max DD {s['dd']:+.2f}")
    peak = [max(0, max(c[:j + 1])) for j in range(len(c))]
    a2.plot(x, [c[j] - peak[j] for j in range(len(c))], color=cols[i % len(cols)], lw=lw)
for d in D['days']:
    a1.axvline(dt.datetime.fromtimestamp(d, dt.UTC), color='grey', lw=0.6, ls=':'); a2.axvline(dt.datetime.fromtimestamp(d, dt.UTC), color='grey', lw=0.6, ls=':')
a1.axhline(0, color='grey', lw=0.6)
a1.set_title(D['title']); a1.set_ylabel('cumulative real SOL'); a1.legend(loc='upper left', fontsize=9)
a2.set_ylabel('drop from peak (SOL)'); a2.set_xlabel('trade open time (UTC)')
import matplotlib.dates as mdates
a2.xaxis.set_major_formatter(mdates.DateFormatter('%d %b %H:%M'))
fig.tight_layout(); fig.savefig(sys.argv[1], dpi=110); print(sys.argv[1])
