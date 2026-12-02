"""Chart: cumulative SOL (4-seed mean), tiers + rug veto 0.3, per model, plus F1 tiers without veto. SIMULATED."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
O = '/root/.hermes/cache/scratch/modelsveto'
C = pd.read_parquet(f'{O}/cum_hourly.parquet'); A = pd.read_csv(f'{O}/table.csv')
t = pd.to_datetime(C.index, unit='s'); keep = t >= pd.Timestamp('2026-11-02')
C = C[keep]; t = t[keep]; C = C - C.iloc[0]
def st(m, v):
    r = A[(A.model == m) & (A.sizing == 'tiers') & (A.veto == v)].set_index('period')
    return f"TUNE {r.loc['TUNE','sol_day']:+.2f}/d DD {r.loc['TUNE','dd']:.2f} | TEST {r.loc['TEST','sol_day']:+.2f}/d DD {r.loc['TEST','dd']:.2f}"
panels = [('F1, fp, copy, ens', ['F1', 'fp', 'copy', 'ens']), ('base, template, shape (F1 for scale)', ['base', 'template', 'shape'])]
col = {'F1': 'black', 'fp': 'tab:blue', 'copy': 'tab:green', 'ens': 'tab:purple', 'base': 'tab:red', 'template': 'tab:orange', 'shape': 'tab:brown'}
fig, ax = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
for a, (ttl, ms) in zip(ax, panels):
    for m in ms:
        k = f'{m}|tiers|veto'
        if k in C: a.plot(t, C[k], color=col[m], lw=2, label=f'{m} + veto  ({st(m, "veto")})')
    a.plot(t, C['F1|tiers|no veto'], color='grey', lw=1.5, ls='--', label=f'F1 no veto (ref)  ({st("F1", "no veto")})')
    if ms[0] != 'F1': a.plot(t, C['F1|tiers|veto'], color='black', lw=1, ls=':', label='F1 + veto (ref)')
    a.axvspan(pd.Timestamp('2026-11-17'), t.max(), color='orange', alpha=0.08)
    a.axhline(0, color='k', lw=0.5); a.set_ylabel('cumulative SOL'); a.grid(alpha=0.3)
    a.set_title(f'SIMULATED - {ttl}: tiers (0.0425 base) + skip if P(rug) >= 0.3, 4-seed mean'); a.legend(fontsize=8.5, loc='upper left')
    a.text(pd.Timestamp('2026-11-17 06:00'), a.get_ylim()[0] * 0.9 + a.get_ylim()[1] * 0.1, 'TEST 17-26 Nov', fontsize=9, color='darkorange')
ax[1].xaxis.set_major_locator(mdates.DayLocator()); ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%d'))
ax[1].set_xlabel('Nov 2026 (UTC); TUNE 2-16 Nov, TEST shaded; DD = 4-seed mean max drawdown')
plt.tight_layout(); out = '/root/.hermes/cache/scratch/clf/pnl_models_rugveto.png'; plt.savefig(out, dpi=110); print(out)
