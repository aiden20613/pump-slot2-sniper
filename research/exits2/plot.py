"""Cumulative SOL (tiers, max-5-open cap, seed mean) BASE vs each retrained exit -> scratch/clf/pnl_exits_retrained.png
(+ copy in research/exits2/). Run with /root/.hermes/venvs/img/bin/python."""
import shutil, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
O = '/root/aiden-bot/research/exits2'; OUT = '/root/.hermes/cache/scratch/clf/pnl_exits_retrained.png'
os.makedirs(os.path.dirname(OUT), exist_ok=True)
NAME = {'BASE': '+30/-20/2m (now)', 'A': '+100/-60/2m', 'B': '+100/-60/5m', 'C': '+50/-30/5m', 'D': '+30/-20/5m'}
COL = {'BASE': 'black', 'A': 'tab:red', 'B': 'tab:orange', 'C': 'tab:purple', 'D': 'tab:blue'}
P = pd.read_parquet(f'{O}/picks.parquet'); P = P[P.keep_cap]
A = pd.read_csv(f'{O}/summary.csv'); A = A[(A['size'] == 'tiers') & A.cap]
ns = P.seed.nunique()
fig, ax = plt.subplots(figsize=(12, 6.5))
for r in [k for k in NAME if k in P.rule.unique()]:
    x = P[P.rule == r].copy(); x['t'] = pd.to_datetime(x.ts, unit='s').dt.floor('h')
    h = x.groupby('t').sol.sum() / ns
    h = h.reindex(pd.date_range('2026-10-30', '2026-11-26', freq='h', inclusive='left')).fillna(0).cumsum()
    te = A[(A.rule == r) & (A.period == 'TEST')].iloc[0]; tu = A[(A.rule == r) & (A.period == 'TUNE')].iloc[0]
    lab = (f"{NAME[r]}{' retrained' if r != 'BASE' else ''}: total {h.iloc[-1]:+.1f} | TUNE {tu.sol_day:+.2f}/d DD {tu.dd:+.2f} | "
           f"TEST {te.sol_day:+.2f}/d DD {te.dd:+.2f}")
    ax.plot(h.index, h.values, color=COL[r], lw=2.2 if r == 'BASE' else 1.6, label=lab)
ax.axvspan(pd.Timestamp('2026-11-17'), pd.Timestamp('2026-11-26'), color='grey', alpha=0.12)
ax.text(pd.Timestamp('2026-11-17 06:00'), ax.get_ylim()[1] * 0.95, 'TEST 17-25 Nov', fontsize=10)
ax.text(pd.Timestamp('2026-10-30 06:00'), ax.get_ylim()[1] * 0.95, 'TUNE 30 Oct-16 Nov', fontsize=10)
ax.axhline(0, color='grey', lw=0.8)
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
ax.set_ylabel('cumulative SOL (seed mean)'); ax.grid(alpha=0.3)
ax.set_title(f'SIMULATED - F1 retrained on each exit rule (walk-forward daily, top 2%), tiers 0.0425x[0.5,1,1,1,2], max 5 open, seeds 1-{ns} mean')
ax.legend(loc='upper left', fontsize=9, bbox_to_anchor=(0, 0.92))
fig.tight_layout(); fig.savefig(OUT, dpi=110); shutil.copy(OUT, f'{O}/pnl_exits_retrained.png'); print(OUT)
