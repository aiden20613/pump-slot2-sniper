"""Live check: would rug model (nowal/full VETO 0.3) or rug memory 30 have saved real live losses?
Window A: closed real live trades opened >= 26 Nov 13:59 UTC; window B: opened >= 27 Nov 00:00 UTC.
26 Nov P(rug): scratch/rugmodel/preds (walk-forward, trained on days < 26 Nov); 27 Nov: scratch/rugmodel_live/preds27
(trained on days <= 26 Nov). Seed 1 (= live F1 seed) and 4-seed mean. Rug memory 30: rugmem-replay dec rows 'blocked'.
"""
import json, glob, re, unicodedata
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/rugmodel'; O = '/root/.hermes/cache/scratch/rugmodel_live'
TA, TB = 1795701540, 1795737600
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300)
TR = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    r = json.loads(l); TR[r['id']] = r
T = pd.DataFrame([dict(id=k, mint=r['mint'], name=r.get('name'), symbol=r.get('symbol'), opened=r.get('opened_at'),
                       closed=r.get('closed_at'), size=r.get('size_sol'), net=r.get('chain_net_sol', r.get('net_sol')),
                       chain=r.get('chain_net_sol') is not None, ret=r.get('ret'), reason=(r.get('sale') or {}).get('reason'),
                       score=r.get('score'), cut=r.get('cutoff'), model=r.get('model'))
                  for k, r in TR.items() if r.get('dry') is False and not r.get('probe') and r.get('state') == 'closed'
                  and (r.get('opened_at') or 0) >= TA]).sort_values('opened').reset_index(drop=True)
T['day'] = np.where(T.opened >= TB, '2026-11-27', '2026-11-26')
T['utc'] = pd.to_datetime(T.opened, unit='s', utc=True).dt.strftime('%d %H:%M:%S')
T['rug'] = T.ret < -0.4
print('closed real live trades', len(T), 'chain-booked', int(T.chain.sum()), 'models', T.model.value_counts().to_dict())
for vn in ('full', 'nowal'):
    Q = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{S}/preds/{vn}_s*.parquet')]); Q = Q[Q.day == '2026-11-26']
    Q = pd.concat([Q, pd.concat([pd.read_parquet(f) for f in glob.glob(f'{O}/preds27/{vn}_s*.parquet')])])
    Q = Q.drop_duplicates(['seed', 'mint', 'day'])
    s1 = Q[Q.seed == 1].groupby(['mint', 'day']).p.first().rename(f'p_{vn}')
    mn = Q.groupby(['mint', 'day']).p.mean().rename(f'pm_{vn}')
    T = T.merge(s1, left_on=['mint', 'day'], right_index=True, how='left').merge(mn, left_on=['mint', 'day'], right_index=True, how='left')
# rug memory 30
B = {}
for l in open(f'{O}/rugmem30.jsonl'):
    r = json.loads(l)
    if r.get('type') == 'dec': B[r['mint']] = bool(r.get('blocked'))
T['rm30'] = T.mint.map(B)
print('missing P(rug): nowal', int(T.p_nowal.isna().sum()), 'full', int(T.p_full.isna().sum()), '; missing rugmem dec', int(T.rm30.isna().sum()))
T['fold'] = T.name.fillna('').map(lambda s: re.sub(r'[^a-z0-9]', '', unicodedata.normalize('NFKD', s).lower()))
T.to_parquet(f'{O}/live_scored.parquet')
OPT = {'nowal VETO 0.3 (s1)': T.p_nowal >= 0.3, 'full VETO 0.3 (s1)': T.p_full >= 0.3,
       'nowal VETO 0.3 (4-seed mean)': T.pm_nowal >= 0.3, 'full VETO 0.3 (4-seed mean)': T.pm_full >= 0.3,
       'rug memory 30': T.rm30.fillna(False).astype(bool)}
def dd(x):
    c = np.cumsum(np.nan_to_num(np.asarray(x, float))); return float((c - np.maximum.accumulate(np.maximum(c, 0))).min()) if len(c) else 0.0
for wn, m in (('A 26 Nov 13:59 -> now', T.opened >= TA), ('B 27 Nov 00:00 -> now', T.opened >= TB)):
    W = T[m]
    print(f'\n== window {wn}: {len(W)} trades, rugs {int(W.rug.sum())}, actual net {W.net.sum():+.4f} SOL, maxDD {dd(W.net.values):+.4f}')
    for on, sk in OPT.items():
        k = sk[m]
        print(f'  {on:30s} net {W.net[~k].sum():+.4f}  (saves {W.net[~k].sum()-W.net.sum():+.4f}) maxDD {dd(W.net[~k].values):+.4f} | skipped {int(k.sum())}, '
              f'rugs among skipped {int((k & W.rug).sum())}/{int(W.rug.sum())}, skipped SOL {W.net[k].sum():+.4f}')
NAMES = ['n3oncoin', 'bazucat', 'niggy', 'cashinu', 'cipher', 'openaiofficialteam', 'turkeycoin', 'purrcoin']
print('\n== factory names (window A)')
for nm in NAMES:
    X = T[T.fold == nm]
    if not len(X): X = T[T.fold.str.contains(nm)]
    print(f'\n-- {nm}: {len(X)} buys, net {X.net.sum():+.4f}, rugs {int(X.rug.sum())}; nowal-veto net {X.net[~(X.p_nowal>=0.3)].sum():+.4f} '
          f'full-veto net {X.net[~(X.p_full>=0.3)].sum():+.4f} rm30 net {X.net[~X.rm30.fillna(False).astype(bool)].sum():+.4f}')
    print(X[['utc', 'name', 'size', 'ret', 'net', 'p_nowal', 'pm_nowal', 'p_full', 'pm_full', 'rm30']].round(3).to_string(index=False))
print('\n== 5 biggest losses (window A)')
print(T.nsmallest(5, 'net')[['utc', 'name', 'size', 'ret', 'net', 'reason', 'p_nowal', 'p_full', 'pm_nowal', 'pm_full', 'rm30']].round(3).to_string(index=False))
print('\n== 5 biggest losses (window B)')
print(T[T.opened >= TB].nsmallest(5, 'net')[['utc', 'name', 'size', 'ret', 'net', 'p_nowal', 'p_full', 'rm30']].round(3).to_string(index=False))
print('\n== top repeated names in window A')
print(T.groupby('fold').agg(n=('net', 'size'), net=('net', 'sum'), rugs=('rug', 'sum')).query('n>=2').sort_values('net').to_string())

print('\nmissing:'); print(T[T.p_nowal.isna() | T.net.isna() | T.rm30.isna()][['utc','name','net','ret','p_nowal','rm30','chain']].to_string(index=False))
