import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
O = '/root/.hermes/cache/scratch/slow'
P = pd.read_csv(f'{O}/paths.csv')
N = pd.read_csv(f'{O}/grp_n.csv', index_col=0).iloc[:, 0].to_dict()
P = P[P.sec > 0]
x = P.sec / 60
fig, ax = plt.subplots(figsize=(10, 5.5))
spec = [('slow', 'tab:green', 'Slow growers (25 SOL after >=10 min, no slot >25% of climb)'),
        ('fast', 'tab:red', 'Fast pumps (25 SOL within 2 min or one slot >50%)'),
        ('mid', 'tab:orange', 'Reached 25 SOL, in between'),
        ('dead', 'tab:gray', 'Dead / never reached 25 SOL')]
for g, c, lab in spec:
    ax.plot(x, P[g], color=c, lw=2.2, label=f'{lab}  n={N[g]:,}')
    ax.fill_between(x, P[f'{g}_q25'], P[f'{g}_q75'], color=c, alpha=0.12)
ax.axhline(85, color='k', ls=':', lw=1)
ax.text(0.02, 86.5, 'graduation ~85 SOL', fontsize=8)
ax.axvline(2, color='tab:blue', ls='--', lw=1)
ax.text(2.1, 70, 'our 2-min time limit', color='tab:blue', fontsize=8)
ax.set_xscale('log')
ax.set_xticks([1 / 60, 0.1, 0.5, 1, 2, 5, 10, 30, 60, 120, 360])
ax.set_xticklabels(['1s', '6s', '30s', '1m', '2m', '5m', '10m', '30m', '1h', '2h', '6h'])
ax.set_xlabel('time after launch (log scale)')
ax.set_ylabel('real SOL in the bonding curve (median, band = 25-75%)')
ax.set_ylim(0, 92)
ax.set_title('SOL-paired pump.fun launches 20-24 Nov 2026: median curve path by group (pump-feed recordings, MEASURED)')
ax.title.set_fontsize(10)
ax.legend(loc='upper left', fontsize=8.5, frameon=False, bbox_to_anchor=(0, 0.93))
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig('/root/.hermes/cache/scratch/clf/slow_growers.png', dpi=130)
print('ok')
