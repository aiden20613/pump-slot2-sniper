"""Chart: LIVE real SOL vs the REPLAY result of the same coins (paper outcome ret x the live size), V1F since it went on + FP live."""
import json, datetime as dt, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as mdates
B = '/root/aiden-bot/'
OUT = {json.loads(l)['mint']: json.loads(l) for l in open(B + 'data/outcomes.jsonl')}
def trades(d):
    T = {}
    for l in open(B + d + '/trades.jsonl'):
        t = json.loads(l)
        if not t.get('dry') and not t.get('probe'): T[t['id']] = t
    return sorted([t for t in T.values() if t.get('state') == 'closed' and t.get('net_sol') is not None and (t.get('stack') or {}).get('leg') != 2], key=lambda t: t['closed_at'])
P = {}
for l in open(B + 'data/trades.jsonl'):
    t = json.loads(l)
    if t.get('model') == 'fp' and t.get('net_sol') is not None and not t.get('gap'): P[t['mint']] = t
fig, ax = plt.subplots(1, 2, figsize=(15, 5.6))
for a, d, t0, title in ((ax[0], 'data-live', 1796226139, 'V1F bot (aiden-live), since V1F went on 2 Dec 15:42 UTC'), (ax[1], 'data-live-fp', 0, 'FP bot (aiden-live-fp), since it started 3 Dec 23:02 UTC')):
    xs = [t for t in trades(d) if t['opened_at'] >= t0]
    tt = [dt.datetime.fromtimestamp(t['closed_at'], dt.timezone.utc) for t in xs]
    c = r = 0; C = []; R = []
    for t in xs:
        c += t['net_sol']; C.append(c)
        o = OUT.get(t['mint']); r += (o['ret'] if o else t['ret']) * t['size_sol']; R.append(r)
    a.plot(tt, R, color='tab:blue', lw=1.6, label=f'REPLAY result of the same coins at the live size: {R[-1]:+.3f} SOL')
    a.plot(tt, C, color='black', lw=2.2, label=f'LIVE real SOL: {C[-1]:+.3f} ({len(xs)} trades)')
    if d == 'data-live-fp':
        t1 = xs[0]['opened_at']; pp = sorted([p for p in P.values() if p['ts'] >= t1 - 2], key=lambda p: p['ts'] + p['secs'])
        pc = 0; PC = []
        for p in pp: pc += p['net_sol'] * 0.5; PC.append(pc)
        a.plot([dt.datetime.fromtimestamp(p['ts'] + p['secs'], dt.timezone.utc) for p in pp], PC, color='tab:orange', lw=1.4, ls='--', label=f'PAPER fp at 0.05 (incl. 2 coins live failed to buy): {PC[-1]:+.3f}')
    a.axhline(0, color='grey', lw=0.8, ls='--'); a.set_title(title, fontsize=11); a.legend(fontsize=9, loc='lower left'); a.grid(alpha=0.3)
    a.xaxis.set_major_formatter(mdates.DateFormatter('%d %b\n%H:%M')); a.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=7)); a.set_ylabel('cumulative SOL')
fig.suptitle('LIVE vs REPLAY on the same coins (UTC)', fontsize=13)
plt.tight_layout(); plt.savefig(B + 'research/live/pnl_recent_vs_replay.png', dpi=105)
print('ok')
