"""What happens AFTER 2 minutes: 3 Dec launches 00:00-12:42 UTC, full trade paths from pump-feed relay (extract.py).
Entry = curve price after slot-2 (last event with slot <= trig_slot, else the create price). Multiples vs entry, by group."""
import glob, json, numpy as np, pandas as pd
W = '/root/.hermes/cache/scratch/after2m'
T = pd.read_parquet(f'{W}/targets.parquet')
EV = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{W}/ev/*.parquet')]).sort_values(['mid', 'slot', 'seq'])
EV['px'] = EV.vsr / EV.vtr
R = {json.loads(l)['mint']: json.loads(l) for l in open('/root/.hermes/cache/scratch/fix1203/replay.jsonl')}
P = {}
for l in open('/root/aiden-bot/data/decisions.jsonl'):
    d = json.loads(l)
    if 1796256000 <= d['ts'] < 1796301700: P[d['mint']] = any(d['buy'].values())
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= 1796255700: O[o['mint']] = o
rows = []
for mid, g in EV.groupby('mid'):
    t = T.iloc[mid]; r = R.get(t.mint)
    if r is None or t.mint not in O or t.t0 > 1796301700: continue
    ts = g.ets.to_numpy(); px = g.px.to_numpy(); sl = g.slot.to_numpy()
    pre = px[sl <= t.trig]; e = pre[-1] if len(pre) else px[0]
    rel = ts - t.t0
    def mx(a, b):
        m = (rel > a) & (rel <= b); return px[m].max() / e if m.any() else np.nan
    def at(x):
        m = rel <= x; return px[m][-1] / e if m.any() else 1.0
    f = r.get('f1fix') or {}
    pick = (r['score'] >= r['cut']) or (f.get('s') is not None and f['s'] >= min(f['cut'], 0.025)) or P.get(t.mint, False)
    rows.append(dict(mint=t.mint, pick=pick, why=O[t.mint]['why'], m2=mx(0, 120), m10=mx(120, 600), m30=mx(120, 1800), m60=mx(120, 3600),
                     p2=at(120), p10=at(600), p30=at(1800), p60=at(3600), maxsol=g.vsr.max() / 1e9, grad=g.vsr.max() / 1e9 >= 113,
                     alive=(rel > 600).sum() > 0))
D = pd.DataFrame(rows); D.to_parquet(f'{W}/after2m.parquet')
print('coins', len(D), 'picked', D.pick.sum())
def tab(x, lab):
    n = len(x)
    s = (f'{lab:34s} n {n:5d} | max after 2m (2-60 min): >=2x {np.mean(x.m60 >= 2)*100:4.1f}%  >=5x {np.mean(x.m60 >= 5)*100:4.1f}%  >=10x {np.mean(x.m60 >= 10)*100:4.1f}%'
         f' | price at 2m/10m/30m/60m vs entry (median) {x.p2.median():.2f}/{x.p10.median():.2f}/{x.p30.median():.2f}/{x.p60.median():.2f}'
         f' | still trading after 10m {x.alive.mean()*100:3.0f}%  graduated {x.grad.mean()*100:4.1f}%')
    print(s)
tab(D[~D.pick], 'LEFTOVER all')
tab(D[~D.pick & (D.why == 'time limit')], 'LEFTOVER, our 2m sell = time limit')
tab(D[~D.pick & (D.why == 'take profit')], 'LEFTOVER, would have hit +30%')
tab(D[~D.pick & (D.why == 'stop loss')], 'LEFTOVER, would have hit -20%')
tab(D[D.pick], 'PICKED all')
# would "hold 60 min" pay on leftovers? value at 60m relative to entry, mean
for lab, x in (('LEFTOVER', D[~D.pick]), ('PICKED', D[D.pick])):
    print(f'{lab}: if bought at slot 2 and held to 60 min: mean {np.nanmean(x.p60 - 1)*100:+.1f}%  median {np.nanmedian(x.p60 - 1)*100:+.1f}%  '
          f'share >0 {np.mean(x.p60 > 1)*100:.0f}%  share <0.2x (dead) {np.mean(x.p60 < 0.2)*100:.0f}%')
big = D[~D.pick & (D.m60 >= 10)].sort_values('m60', ascending=False)
print('\nleftover coins that reached >=10x of the slot-2 price after 2 min:', len(big))
print(big[['mint', 'why', 'm2', 'm60', 'p60', 'maxsol', 'grad']].head(12).round(2).to_string(index=False))
