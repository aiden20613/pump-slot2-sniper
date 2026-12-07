"""parity.py --seeds OUT | parity.py OUT: trusted-whale build (target-whalek whale-replay --min-prior-buys 3) vs the backtest
research/whaleexit/trusted.py variant 'whale has >= 3 whale buys'.
  --seeds OUT: OUT/seed_<D>.jsonl = the backtest's whale rows (same files, deduped on (mint, user, ets)) with ets before the
               replay's first hour (D-1 22:00 UTC): each day's replay starts with the history the backtest had there.
  OUT:         runs trusted.py's selection code (exec of its source up to the DD3RiC check, same inputs) and compares the
               replay's buy flags by mint on its signal table R (30 Nov - 7 Dec), then max-5 P&L / worst drop at 0.03 with
               the replay's selection on the same outcomes.
run: /root/skadoosh-pump/.venv/bin/python parity.py OUT > OUT/PARITY.txt"""
import sys, json, glob, os, collections, datetime as dt
DAYS = ['2026-11-30', '2026-12-01', '2026-12-02', '2026-12-03', '2026-12-04', '2026-12-05', '2026-12-06', '2026-12-07']
SRC = sorted(glob.glob('/root/.hermes/cache/scratch/whalec2/rp_P2_final/2026-*.jsonl')) + ['/root/.hermes/cache/scratch/whaleexit/rp/2026-12-07.jsonl']
TRUSTED = '/root/aiden-bot/research/whaleexit/trusted.py'


def ts(d):
    return int(dt.datetime.strptime(d, '%Y-%m-%d').replace(tzinfo=dt.timezone.utc).timestamp())


if sys.argv[1] == '--seeds':
    out = sys.argv[2]; os.makedirs(out, exist_ok=True)
    W = {}
    for f in SRC:
        for l in open(f):
            if '"whale"' in l:
                d = json.loads(l)
                if d['type'] == 'whale': W[(d['mint'], d['user'], d['ets'])] = d
    WH = sorted(W.values(), key=lambda w: w['ets'])
    for D in DAYS:
        start = ts(D) - 7200
        rows = [w for w in WH if w['ets'] < start]
        with open(f'{out}/seed_{D}.jsonl', 'w') as fo:
            for w in rows: fo.write(json.dumps({'ets': w['ets'], 'mint': w['mint'], 'user': w['user'], 'sol': w['sol']}) + '\n')
        print(D, 'seed events', len(rows))
    sys.exit(0)

out = sys.argv[1]
import numpy as np, pandas as pd
src = open(TRUSTED).read().split('# DD3RiC check')[0]
g = {}
exec(compile(src, TRUSTED, 'exec'), g)
R, V, sim, L, triggers, hist = g['R'], g['V'], g['sim'], g['L'], g['triggers'], g['hist']
bt = V['whale has >= 3 whale buys']
# the replay: decisions of launches with t0 in its own day (warm-up hours belong to the neighbour day's replay)
dec = {}
for D in DAYS:
    lo, hi = ts(D), ts(D) + 86400
    for l in open(f'{out}/{D}.jsonl'):
        d = json.loads(l)
        if d['type'] == 'dec' and lo <= d['t0'] < hi: dec[d['mint']] = d
rp_buy = np.array([bool(dec.get(m, {}).get('buy')) for m in R.mint])
rp_rule = np.array([bool(dec.get(m, {}).get('rule_buy')) for m in R.mint])
seen = np.array([m in dec for m in R.mint])
print(f'backtest signal table R: {len(R)} rule signals 30 Nov - 7 Dec; decided by the replay {seen.sum()}; rule signal in the replay {rp_rule.sum()}')
agree = (rp_buy == bt)
print(f'\nTRUSTED (K=3) BUY FLAGS BY MINT: backtest {bt.sum()} buys, replay {rp_buy.sum()}; same verdict {agree.sum()}/{len(R)} = {100*agree.mean():.2f}%; '
      f'both buy {(rp_buy & bt).sum()}, only backtest {(bt & ~rp_buy).sum()}, only replay {(rp_buy & ~bt).sum()}')
ok = R.mint.isin(L.keys()).values
for i in np.where(~agree)[0][:40]:
    m = R.mint.values[i]; d = dec.get(m, {})
    t0, tw = triggers(m) if m in L else (None, [])
    bc = max([len([x for x in hist[w['user']] if x[0] <= t0]) for w in tw], default=0) if t0 else None
    print(f'  {m[:10]} {pd.to_datetime(R.t0.values[i], unit="s")} backtest {bt[i]} (best count {bc}, trig {len(tw)}) | replay buy {d.get("buy")} '
          f'rule {d.get("rule_buy")} count {d.get("w_count")} {str(d.get("w_count_user"))[:6]} seen {m in dec}')
# replay-only signals outside R (rule signals the backtest table doesn't hold)
Rm = set(R.mint)
extra = [d for d in dec.values() if d.get('buy') and d['mint'] not in Rm]
print(f'replay trusted buys not in R: {len(extra)}')
print('\nMAX 5 OPEN, 0.03 SOL, same outcomes (res.parquet out_ret / out_secs):')
for k, s in (('live (any whale)', V['live (any whale)']), ('backtest K=3', bt), ('replay K=3', rp_buy)):
    n, pl, dd, byd = sim(s)
    print(f'  {k:18s} buys {n:5d}  P&L {pl:+6.3f}  worst drop {dd:5.3f} | ' + ' '.join(f'{d[5:]} {v:+.2f}' for d, v in byd.items()))
