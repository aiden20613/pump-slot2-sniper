"""From the cached mint signature lists (no new calls: CAP=0): per coin, failed and successful txs touching the mint at slot <= create+1
(failed = snipes that lost / slippage), by decision time. -> failed01.parquet"""
import os, sys, json
os.environ['CAP'] = '0'; os.environ['CALLTAG'] = 'cacheonly'
sys.path.insert(0, '/root/aiden-bot/research/rugstudy'); import hel
import pandas as pd
S = '/root/.hermes/cache/scratch/rugstudy'
SM = pd.read_parquet(f'{S}/sample.parquet')
T = pd.read_parquet(f'{S}/trades.parquet', columns=['mint', 'sig', 't'])
TR = dict(tuple(T.groupby('mint')))
done = set(json.loads(l)['mint'] for l in open(f'{S}/fx_mint.jsonl'))
rows = []
for r in SM.itertuples():
    if r.mint not in done: continue
    g = TR.get(r.mint); before = None
    if g is not None and len(g):
        gg = g[g.t <= 125]
        if len(gg): before = gg.sig.iloc[-1]
    out = []; pages = 0; ok = True
    while pages < 5:
        p = {'limit': 1000, 'until': r.csig}
        if before: p['before'] = before
        try: s = hel.rpc('getSignaturesForAddress', [r.mint, p])
        except RuntimeError: ok = False; break
        pages += 1
        if s is None: break
        out += s
        if len(s) < 1000: break
        before = s[-1]['signature']
    if not ok: continue
    cs = int(r.cslot)
    e = [x for x in out if x['slot'] <= cs + 1]
    rows.append(dict(mint=r.mint, f_failed_s1=sum(1 for x in e if x['err'] is not None), f_ok_s1=sum(1 for x in e if x['err'] is None),
                     f_failed_s0=sum(1 for x in e if x['err'] is not None and x['slot'] <= cs), complete=int(pages < 5)))
F = pd.DataFrame(rows); F.to_parquet(f'{S}/failed01.parquet'); print(len(F), F.describe().round(1).to_string())
