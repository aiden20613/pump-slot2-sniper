"""Chart: cumulative SOL (4-seed mean, live rule, max 5 open) for F1 (live) vs the 3 best trace variants
(the TUNE-chosen one + the best others by TEST max DD). SIMULATED. -> /root/.hermes/cache/scratch/clf/pnl_traces.png
run with /root/.hermes/venvs/img/bin/python"""
import json, os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
O = '/root/aiden-bot/research/traces'; OUT = '/root/.hermes/cache/scratch/clf/pnl_traces.png'
os.makedirs(os.path.dirname(OUT), exist_ok=True)
C = pd.read_parquet(f'{O}/curves.parquet'); W = pd.read_csv(f'{O}/summary.csv'); ch = json.load(open(f'{O}/chosen.json'))
main = W[W.family.isin(['A', 'B', 'C']) & (W.option != 'F1 (live)')].sort_values(['TEST_dd', 'TEST_sol'], ascending=[False, False])
pick = [ch['overall']] if ch.get('overall') and ch['overall'] != 'F1 (live)' else []
for o in main.option:
    if len(pick) >= 3: break
    if o not in pick: pick.append(o)
if len(sys.argv) > 1: pick = sys.argv[1:]
idx = pd.to_datetime(C.index, unit='s', utc=True)
fig, ax = plt.subplots(figsize=(12, 6))
for a, b, lab, col in (('2026-10-30', '2026-11-17', 'TUNE', '#eef3ff'), ('2026-11-17', '2026-11-26', 'TEST', '#fff3e6'), ('2026-11-26', '2026-11-28', 'NEW', '#eefbe9')):
    ax.axvspan(pd.Timestamp(a, tz='UTC'), pd.Timestamp(b, tz='UTC'), color=col, zorder=0); ax.text(pd.Timestamp(a, tz='UTC'), 0.02, ' ' + lab, transform=ax.get_xaxis_transform(), fontsize=9, color='#555')
def lab(o):
    r = W[W.option == o].iloc[0]
    tag = ' [TUNE-chosen]' if o == ch.get('overall') else ''
    return (f"{o}{tag}: TEST {r.TEST_sol:+.2f}/d DD {r.TEST_dd:+.2f} | TUNE {r.TUNE_sol:+.2f}/d DD {r.TUNE_dd:+.2f} | NEW {r.NEW_sol:+.2f}/d")
ax.plot(idx, C['F1 (live)'], color='black', lw=2.2, label=lab('F1 (live)'))
for o, col in zip(pick, ('#d62728', '#1f77b4', '#2ca02c')):
    ax.plot(idx, C[o], color=col, lw=1.6, label=lab(o))
ax.set_title('SIMULATED: F1 vs F1 + rug-factory traces (walk-forward, 4-seed mean, live rule: top 2%, tiers, max 5 open, +30/-20/2m)')
ax.set_ylabel('cumulative SOL'); ax.legend(loc='upper left', fontsize=8.5); ax.grid(alpha=0.3)
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
plt.setp(ax.get_xticklabels(), rotation=45, fontsize=8)
fig.tight_layout(); fig.savefig(OUT, dpi=130); print(OUT, pick)
