"""Charts: graph.png (wallet graph of the strongest whale group) and pnl_link.png (backtest curves). run: img venv python plot.py"""
import json, csv, collections, random
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
S = '/root/.hermes/cache/scratch/walletlink'; OUT = '/root/aiden-bot/research/walletlink'
C = json.load(open(f'{S}/cases.json')); WH = C['whales']
G = json.load(open(f'{S}/whale_groups.json'))
L = json.load(open(f'{S}/links_strict.json'))['links']
comp = max(G['comps'], key=len)
role = {c: ('pumped' if 'pumped' in v['roles'] else 'copy' if 'copy' in v['roles'] else 'control') for c, v in C['creators'].items()}
rnd = random.Random(3)
nodes = {}; edges = set()
def add(a, b, k):
    edges.add((min(a, b), max(a, b), k))
for w in comp: nodes[w] = 'whale'
for key, ev in L.items():
    w, c = key.split('|')
    if w not in comp or role.get(c) != 'pumped': continue
    if rnd.random() > 0.45: continue
    for e in ev:
        for x in (e['a'], e['b']):
            nodes.setdefault(x, 'whale' if x in WH else role.get(x, 'middle'))
        add(e['a'], e['b'], 'direct' if len(ev) == 1 else 'via')
ctl = [c for c, r in role.items() if r == 'control'][:12]
for c in ctl: nodes[c] = 'control'
for a, b, k, s in G['ww']:
    if a in comp and b in comp and k == 'direct': add(a, b, 'direct')
names = list(nodes); ix = {n: i for i, n in enumerate(names)}; n = len(names)
pos = np.random.RandomState(1).rand(n, 2)
A = np.zeros((n, n))
for a, b, k in edges: A[ix[a], ix[b]] = A[ix[b], ix[a]] = 1
k0 = 0.6 / np.sqrt(n)
for it in range(400):
    d = pos[:, None, :] - pos[None, :, :]; dist = np.sqrt((d ** 2).sum(-1)) + 1e-6
    rep = (k0 ** 2 / dist ** 2)[:, :, None] * d
    att = -(A * dist / k0)[:, :, None] * d
    disp = (rep + att).sum(1)
    ln = np.sqrt((disp ** 2).sum(1)) + 1e-9
    t = 0.05 * (1 - it / 400)
    pos += disp / ln[:, None] * np.minimum(ln, t)[:, None]
    pos += (0.5 - pos) * 0.01  # gravity
pos = (pos - pos.min(0)) / (pos.max(0) - pos.min(0) + 1e-9)
fig, ax = plt.subplots(figsize=(13, 10))
col = dict(whale='#d62728', pumped='#1f77b4', copy='#17becf', middle='#ff7f0e', control='#7f7f7f')
for a, b, k in edges:
    p, q = pos[ix[a]], pos[ix[b]]
    ax.plot([p[0], q[0]], [p[1], q[1]], color='#444' if k == 'direct' else '#bbb', lw=1.2 if k == 'direct' else 0.6, zorder=1)
for r, c in col.items():
    sel = [ix[x] for x in names if nodes[x] == r]
    if sel: ax.scatter(pos[sel, 0], pos[sel, 1], s=260 if r == 'whale' else 70 if r == 'middle' else 45, c=c, label=f'{r} ({len(sel)})', zorder=2, edgecolors='k', linewidths=0.4)
for x in names:
    if nodes[x] == 'whale': ax.annotate(x[:6], pos[ix[x]], fontsize=11, fontweight='bold', xytext=(6, 6), textcoords='offset points')
ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), fontsize=10, title='middle = shared co-signer /\nfunder wallet')
ax.set_title(f"Strongest group: whales {', '.join(w[:6] for w in comp)} linked to the creators of the coins they pumped\n"
             "(sample of pumped creators; lines = co-signed tx / fee paid / SOL or rent moved; grey dots = control creators: no links)", fontsize=11)
ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.savefig(f'{OUT}/graph.png', dpi=100)
# pnl chart
cv = json.load(open(f'{S}/bt_curves.json'))
R = {r['rule']: r for r in csv.DictReader(open(f'{OUT}/bt_link.csv'))}
fig, ax = plt.subplots(figsize=(13, 6.5))
import datetime as dt
for k, (t, c) in cv.items():
    r = R[k]
    ax.plot([dt.datetime.utcfromtimestamp(x) for x in t], c, lw=2.5 if k.startswith('live rule (') else 1.4, color='black' if k.startswith('live rule (') else None,
            label=f"{k}: {float(r['pnl']):+.2f} SOL, drop {float(r['drop']):.2f}, {r['buys']} buys")
ax.axhline(0, color='k', lw=.5); ax.grid(alpha=.3); ax.legend(fontsize=9, loc='upper left'); ax.set_ylabel('cumulative SOL at 0.03 / buy')
ax.set_title("Whale rule 30 Nov - 4 Dec: does 'creator / slot-0 wallets already linked to a whale' (known at create) help?")
plt.tight_layout(); plt.savefig(f'{OUT}/pnl_link.png', dpi=100)
print('nodes', n, 'edges', len(edges))
