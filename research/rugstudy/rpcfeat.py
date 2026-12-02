"""RPC-derived features per sample coin (creator history/funding, early-buyer wallet history, pre-buy token transfers/ATAs,
unbought sellers' token source). -> rpc_feats.parquet"""
import json, os, collections, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/rugstudy'
C = pd.read_parquet(f'{S}/coins.parquet', columns=['mint', 'ts', 'creator', 'cslot', 'rug', 'secs'])
ci = C.set_index('mint')
ALLC = pd.read_parquet(f'{S}/rx/creates_all.parquet', columns=['mint', 'ts', 'creator'])
cr_first = ALLC.sort_values('ts').groupby('creator').ts.first().to_dict()  # first time a wallet created a coin in the window
rugvis = C[C.rug].assign(vis=lambda x: x.ts + 2 + x.secs)
cr_rug_vis = rugvis.groupby('creator').vis.min().to_dict()
def rd(f):
    if not os.path.exists(f): return []
    out = []
    for l in open(f):
        try: out.append(json.loads(l))
        except Exception: pass
    return out
rows = {}
for k in rd(f'{S}/fx_creator.jsonl'):
    m = k['mint']; t0 = k.get('t0') or ci.ts.get(m); d = rows.setdefault(m, dict(mint=m))
    if k.get('err'): continue
    n = k['n_prior']; d['k_prior_n'] = n
    d['k_age_s'] = (t0 - k['oldest_bt']) if k.get('oldest_bt') else 0.0
    d['k_age_known'] = int(n < 100)
    d['k_last_gap_s'] = (t0 - k['newest_bt']) if k.get('newest_bt') else np.nan
    f = [x for x in k.get('fund', []) if (x.get('delta') or 0) > 0]
    if f:
        x = f[0]; d['k_fund_sol'] = x['delta'] / 1e9; d['k_fund_gap_s'] = t0 - (x.get('bt') or t0)
        src = x['src'][0][0] if x.get('src') else x.get('signer'); d['k_funder'] = src
        d['k_fund_plain'] = int(set(p[:6] for p in x.get('progs', [])) <= {'111111', 'Comput'})
        d['k_funder_prev_creator'] = int(src in cr_first and cr_first[src] < t0)
        d['k_funder_prev_rug_creator'] = int(src in cr_rug_vis and cr_rug_vis[src] < t0 + 1)
    else:
        d['k_fund_sol'] = 0.0
for b in rd(f'{S}/fx_buyers.jsonl'):
    m = b['mint']; t0 = b['t0']; d = rows.setdefault(m, dict(mint=m)); bs = [x for x in b['buyers'] if x.get('n') is not None]
    if not bs: continue
    n = np.array([x['n'] for x in bs]); sol = np.array([x['sol'] for x in bs])
    gap = np.array([(t0 - x['newest_bt']) if x.get('newest_bt') else 1e9 for x in bs])
    age = np.array([(t0 - x['oldest_bt']) if (x.get('oldest_bt') and x['n'] < 50) else 1e9 for x in bs])
    fresh = n <= 3
    d['b_n'] = len(bs); d['b_fresh_share'] = fresh.mean(); d['b_fresh_sol_share'] = sol[fresh].sum() / max(sol.sum(), 1e-9)
    d['b_veteran_share'] = (n >= 50).mean(); d['b_prior_med'] = float(np.median(n))
    d['b_funded_60s_share'] = (gap <= 60).mean(); d['b_age_1h_share'] = (age <= 3600).mean()
    d['b_fresh_n'] = int(fresh.sum()); d['b_n_zero'] = int((n == 0).sum())
TX = rd(f'{S}/fx_tx.jsonl')
per = collections.defaultdict(list)
for t in TX: per[t['mint']].append(t)
for mm in rd(f'{S}/fx_mint.jsonl'):
    m = mm['mint']; d = rows.setdefault(m, dict(mint=m)); r = ci.loc[m]; cr = r.creator
    d['m_n_sigs'] = mm['n_sigs']; d['m_n_failed'] = mm['n_err']; d['m_n_noncurve'] = mm['n_nc']; d['m_n_early_nc'] = mm['n_early']
    xs = per.get(m, [])
    for lim, tag in ((1, 's1'), (2, 's2')):
        e = [t for t in xs if t.get('rel', 99) <= lim]
        xf = [x for t in e for x in t.get('xf', [])]
        rec = {x['dst_own'] for x in xf if x.get('dst_own')}
        d[f'm_xfer_{tag}'] = len(xf); d[f'm_xfer_rcpt_{tag}'] = len(rec)
        d[f'm_ata_tx_{tag}'] = sum(1 for t in e if t.get('n_ata', 0) > 0)
        d[f'm_nc_tx_{tag}'] = len(e)
        d[f'm_xfer_from_dev_{tag}'] = sum(1 for x in xf if x.get('src_own') == cr)
    # hindsight 0-30 s
    xf = [(t['t'], x) for t in xs for x in t.get('xf', []) if t.get('t', 999) <= 30]
    d['h_xfer_30s'] = len(xf); d['h_xfer_rcpt_30s'] = len({x['dst_own'] for _, x in xf if x.get('dst_own')})
    d['h_closes_30s'] = sum(len(t.get('closes', [])) for t in xs if t.get('t', 999) <= 30)
    d['m_sampled'] = mm['fetched']; d['m_trunc'] = int(mm['n_t30'] > 10)
    if mm['pages'] >= 5 and (mm.get('first_bt') or 0) - int(r.ts) > 1:  # signature pages never reached the launch: early txs unknown
        for k in list(d):
            if k.startswith('m_') and k not in ('m_n_sigs', 'm_n_failed', 'm_n_noncurve'): d[k] = np.nan
        d['m_early_missing'] = 1
for u in rd(f'{S}/fx_unbought.jsonl'):
    m = u['mint']; d = rows.setdefault(m, dict(mint=m)); r = ci.loc[m]; cr = r.creator
    src = collections.Counter(); rels = []; gaps = []
    for s in u['sellers']:
        for g in s.get('got', []):
            for x in g.get('xf', []):
                if x.get('dst_own') == s['w']:
                    so = x.get('src_own')
                    src['dev' if so == cr else 'other'] += 1; rels.append(g['rel']); gaps.append(s['sell_t'] - g['t'])
    d['u_n_sellers'] = len(u['sellers']); d['u_found'] = sum(src.values()); d['u_from_dev'] = src['dev']
    d['u_xfer_rel_min'] = min(rels) if rels else np.nan; d['u_xfer_to_sell_s'] = float(np.median(gaps)) if gaps else np.nan
F = pd.DataFrame(list(rows.values()))
F.to_parquet(f'{S}/rpc_feats.parquet'); print(F.shape); print(F.describe().T.round(2).to_string())
