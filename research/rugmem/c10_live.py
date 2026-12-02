# C10 applied to the REAL live trades (real SOL at real sizes).
# Exact C10 (any launch with the same folded name/symbol rugged visibly in the last 10 min) needs every launch's
# outcome: pipeline/launches parquet covers up to the end of the last exported UTC day. After that (today) only the
# rugs aiden-live itself bought are known -> approximation A10 (own-trade memory), shown separately.
import json, glob, unicodedata, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as mdates
HOMO = str.maketrans('аеорсухіјѕԁԛԝАВЕКМНОРСТХІЈЅ', 'aeopcyxijsdqwABEKMHOPCTXIJS')
def fold(s):
    s = unicodedata.normalize('NFKC', str(s or '')).translate(HOMO).lower()
    return ''.join(ch for ch in s if ch.isalnum())
recs = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe'): recs[t.get('id') or t['mint']] = t
L = pd.DataFrame([dict(mint=t['mint'], ts=t['t0'], net=t['net_sol'], ret=t['ret'], name=t.get('name'), sym=t.get('symbol'),
                       exit=((t.get('sale') or {}).get('ms') or 0) / 1000 or t['t0'] + 20)
                  for t in recs.values() if t.get('state') == 'closed' and t.get('net_sol') is not None]).sort_values('ts').reset_index(drop=True)
days = sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-11-*.parquet'))[-6:]
A = pd.concat([pd.read_parquet(f, columns=['mint', 'ts', 'name', 'symbol', 'ret', 'secs']) for f in days])
cover_end = A.ts.max()
A = A[A.ret < -0.4]
A['vis'] = A.ts + 2 + A.secs.fillna(0)
A['kn'] = A.name.map(fold); A['ks'] = A.symbol.map(fold)
A = A.sort_values('vis')
vis = A.vis.to_numpy(); kn = A.kn.to_numpy(); ks = A.ks.to_numpy(); am = A.mint.to_numpy()
def c10(row):
    i, j = np.searchsorted(vis, row.ts - 600), np.searchsorted(vis, row.ts)
    n, s = fold(row['name']), fold(row['sym'])
    return any(am[x] != row.mint and ((n and kn[x] == n) or (s and ks[x] == s)) for x in range(i, j))
def a10(k):
    r = L.loc[k]; n, s = fold(r['name']), fold(r['sym'])
    P = L[(L.ret < -0.4) & (L.exit < r.ts) & (L.exit >= r.ts - 600)]
    return any((n and fold(q) == n) or (s and fold(w) == s) for q, w in zip(P['name'], P['sym']))
L['exact'] = L.ts < cover_end
L['skip'] = [c10(r) if r.exact else a10(k) for k, r in L.iterrows()]
def stats(d):
    c = d.net.cumsum(); return d.net.sum(), (c - c.cummax()).min()
E = L[L.exact]; T = L[~L.exact]
et = lambda t: pd.Timestamp(t, unit='s', tz='UTC').tz_convert('America/New_York').strftime('%b %d %H:%M')
print(f'live real trades {len(L)}; exact C10 period {et(L.ts.min())} .. {et(cover_end)} ET ({len(E)} trades); after it (approx A10): {len(T)} trades')
for lab, d in (('exact C10 period', E), ('today, A10 approx', T), ('whole live history', L)):
    a, ad = stats(d); b, bd = stats(d[~d.skip])
    print(f'{lab:20s} actual {a:+.3f} SOL (DD {ad:+.3f}) | with rule {b:+.3f} SOL (DD {bd:+.3f}) | skipped {int(d.skip.sum())} trades, {int((d.skip & (d.ret < -0.4)).sum())} rugs, their net {d[d.skip].net.sum():+.3f}')
x = pd.to_datetime(L.ts, unit='s', utc=True).dt.tz_convert('America/New_York').dt.tz_localize(None)
fig, ax = plt.subplots(figsize=(12, 5.4), dpi=120)
fig.patch.set_facecolor('#0A0C0F'); ax.set_facecolor('#101318')
a, ad = stats(L); b, bd = stats(L[~L.skip])
ax.step(x, L.net.cumsum(), where='post', color='#E5544B', lw=1.8, label=f'live, real: {a:+.3f} SOL · max DD {ad:+.3f}')
ax.step(x, L.net.where(~L.skip, 0).cumsum(), where='post', color='#3FB97A', lw=2.2, label=f'same trades with rug memory: {b:+.3f} SOL · max DD {bd:+.3f}')
ax.axvline(pd.Timestamp(cover_end, unit='s', tz='UTC').tz_convert('America/New_York').tz_localize(None), color='#56606C', ls=':', lw=1)
ax.text(pd.Timestamp(cover_end, unit='s', tz='UTC').tz_convert('America/New_York').tz_localize(None), ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 0,
        '  ← exact C10 | own-rug memory (A10) →', color='#7D8693', fontsize=9, va='top')
ax.axhline(0, color='#39414C', lw=1, ls='--')
ax.set_title('Real live bot, real SOL (sizes 0.02–0.1) · with and without rug memory · ET', color='#E7E9EC')
ax.tick_params(colors='#7D8693'); [s.set_color('#1D222A') for s in ax.spines.values()]
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d %H:%M')); ax.grid(color='#161A20'); ax.set_ylabel('SOL', color='#7D8693')
ax.legend(facecolor='#12161C', edgecolor='#2A313B', labelcolor='#E7E9EC', loc='lower left')
out = '/root/aiden-bot/research/rugmem/c10_live.png'
plt.tight_layout(); plt.savefig(out, facecolor=fig.get_facecolor()); print(out)
