"""Summary tables from eval.py output (TAG): TUNE choice per family, headline table, per-day TEST/EXT, SOL bot same days.
TUNE rule (choose on TUNE only): variants with TUNE SOL/day > 0; best worst-seed TUNE DD (rounded 0.01), then TUNE SOL/day
(traps: on family sizing = tiers with the trap 2x cap, since D only changes size)."""
import sys, numpy as np, pandas as pd
NM = '/root/aiden-bot/research/nonsol-newmodels'; TAG = sys.argv[1]
R = pd.read_csv(f'{NM}/runs_{TAG}.csv'); L = pd.read_parquet(f'{NM}/legs_{TAG}.parquet')
SRCN = {'S': 'SOL-trained', 'N': 'non-SOL-trained', 'P': 'pooled', '-': 'imported'}
def agg(g):
    return pd.Series(dict(n=g.seed.nunique(), buys=g.buys_day.mean(), pct=g.pct_buy.mean(), sol=g.sol_day.mean(), smin=g.sol_day.min(),
                          smax=g.sol_day.max(), dd=g.dd.mean(), ddw=g.dd.min(), wday=g.worst_day.min(), crash=g.crash.mean(), fac=g.fac.mean(),
                          broad=g.broad.mean(), s1=g.s1_day.mean(), s2=g.s2_day.mean(), tier=g.tier_day.mean(), tdd=g.tier_dd.min()))
A = R.groupby(['fam', 'var', 'src', 'per']).apply(agg, include_groups=False).reset_index()
key = ['fam', 'var', 'src']
T = A[A.per == 'TUNE'].set_index(key)
ch = []
for fam in ['facgate', 'facspec', 'rwfix', 'traps']:
    t = T.loc[fam] if fam in T.index.get_level_values(0) else None
    if t is None: continue
    if fam == 'traps':   # traps D is a SIZING rule: choose on the family sizing (tiers, no 2x if trap), not flat size
        t = t.assign(sol=t.tier, ddw=t.tdd)
    t = t[t.sol > 0].copy()
    if not len(t): ch.append((fam, None)); continue
    t['ddr'] = t.ddw.round(2); t = t.sort_values(['ddr', 'sol'], ascending=[False, False])
    ch.append((fam, (fam,) + tuple(t.index[0])))
out = ['TUNE CHOICE per family (TUNE only: TUNE SOL/day > 0, best worst-seed TUNE DD rounded 0.01, then TUNE SOL/day):']
for fam, c in ch: out.append(f'  {fam:8s} -> ' + (f'{c[1]} [{SRCN[c[2]]}]' if c else 'none with TUNE profit > 0'))
allT = T[(T.sol > 0) & (T.index.get_level_values(0) != 'BASE') & (T.index.get_level_values(0) != '-')].copy()
allT['ddr'] = allT.ddw.round(2); allT = allT.sort_values(['ddr', 'sol'], ascending=[False, False])
over = allT.index[0]
out.append(f'  OVERALL TUNE choice -> {over[1]} [{SRCN[over[2]]}] ({over[0]})')
def line(k):
    f, v, s = k; r = {p: A[(A.fam == f) & (A['var'] == v) & (A.src == s) & (A.per == p)].iloc[0] for p in ('TUNE', 'TEST', 'EXT', 'T+E')}
    return (f'{v[:30]:30s} {SRCN[s][:12]:12s} {int(r["TEST"].n)}s {r["TEST"].buys:5.0f} {r["T+E"].pct:+6.2f} | '
            f'{r["TUNE"].sol:+.3f} {r["TUNE"].dd:+.2f}/{r["TUNE"].ddw:+.2f} | {r["TEST"].sol:+.3f} ({r["TEST"].smin:+.3f}..{r["TEST"].smax:+.3f}) {r["TEST"].dd:+.2f}/{r["TEST"].ddw:+.2f} | '
            f'{r["EXT"].sol:+.3f} {r["EXT"].dd:+.2f}/{r["EXT"].ddw:+.2f} | {r["T+E"].sol:+.3f} {r["T+E"].wday:+.3f} {r["T+E"].crash:4.1f} {r["T+E"].fac:4.1f} | '
            f'{r["T+E"].s1:+.3f} {r["T+E"].s2:+.3f} | {r["T+E"].tier:+.3f} {r["T+E"].tdd:+.2f}')
hdr = ('variant                        training     sd b/d  %/buy | TUNE/d  DD mean/worst | TEST/d (seed range)        DD mean/worst | EXT/d  DD m/w     | '
       'T+E/d  worstday crash% fac% | swap -0.0005/tr, 0.5%/leg (T+E/d) | family sizing T+E/d, worstDD')
out += ['', 'HEADLINE (flat 0.05 a buy unless noted; SOL/day; DD = max drawdown at 0.05; %/buy, crash%, fac% on TEST+EXT)', hdr]
keys = list(dict.fromkeys([c for _, c in ch if c] + [over]))
out.append('-- TUNE-chosen per family:')
out += [line(k) for k in keys]
out.append('-- every variant tested (for reading the table yourself):')
for k in sorted(set(map(tuple, A[['fam', 'var', 'src']].drop_duplicates().to_numpy())), key=lambda x: (x[0], x[1], x[2])):
    out.append(line(k))
# SOL bot same days
S = pd.read_parquet('/root/aiden-bot/research/facgate/legs_final.parquet'); S = S[(S['var'] == 'BASE') & (S.tday <= '2026-11-29')]
PER = {'TUNE': ('2026-10-30', '2026-11-16'), 'TEST': ('2026-11-17', '2026-11-24'), 'EXT': ('2026-11-25', '2026-11-29')}
ND = {'TUNE': 18, 'TEST': 8, 'EXT': 5}
def dd(x):
    c = np.cumsum(x); return float(min(0.0, (c - np.maximum.accumulate(np.maximum(c, 0))).min())) if len(c) else 0.0
sb = []
for p, (a, b) in PER.items():
    v = [(g[(g.tday >= a) & (g.tday <= b)].sol.sum() / ND[p], dd(g[(g.tday >= a) & (g.tday <= b)].sort_values('ts').sol.to_numpy()),
          len(g[(g.tday >= a) & (g.tday <= b)]) / ND[p]) for _, g in S.groupby('seed')]
    sb.append(f'{p} {np.mean([x[0] for x in v]):+.3f}/d DD {np.mean([x[1] for x in v]):+.2f}/{min(x[1] for x in v):+.2f} buys/d {np.mean([x[2] for x in v]):.0f}')
out += ['', 'SOL BOT same days (V1F live rule, tiers x0.0425, max 5; facgate BASE legs, 4 seeds): ' + ' | '.join(sb)]
# per day TEST/EXT
pd_ = []
for k in keys + [('BASE', 'non-SOL BASE C q98 (nonsol-exits)', '-'), ('BASE', 'non-SOL BASE B q98 (nonsol-exits)', '-')]:
    g = L[(L.fam == k[0]) & (L['var'] == k[1]) & (L.src == k[2]) & (L.tday >= '2026-11-17')]
    d = g.groupby(['tday', 'seed']).sol.sum().groupby('tday').mean().rename(f'{k[1][:22]} [{k[2]}]')
    pd_.append(d)
sd = S[S.tday >= '2026-11-17'].groupby(['tday', 'seed']).sol.sum().groupby('tday').mean().rename('SOL bot')
D = pd.concat(pd_ + [sd], axis=1).reindex(pd.date_range('2026-11-17', '2026-11-29').strftime('%Y-%m-%d')).fillna(0)
out += ['', 'PER DAY TEST/EXT (SOL, seed mean, flat 0.05 for non-SOL)', D.round(3).to_string()]
txt = '\n'.join(out); open(f'{NM}/report_{TAG}.txt', 'w').write(txt + '\n'); print(txt)
pd.Series({'chosen': [list(c) if c else None for _, c in ch], 'overall': list(over)}).to_json(f'{NM}/choice_{TAG}.json')
