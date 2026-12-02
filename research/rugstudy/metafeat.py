"""Metadata + pump.fun API features. Causal versions only count earlier coins (ts_j < ts) and results visible before ts+1.
-> meta_feats.parquet"""
import json, os, re, collections, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/rugstudy'
C = pd.read_parquet(f'{S}/coins.parquet', columns=['mint', 'ts', 'creator', 'rug', 'secs', 'name', 'symbol'])
M = pd.DataFrame([json.loads(l) for l in open(f'{S}/meta.jsonl')]).drop_duplicates('mint')
D = C.merge(M, on='mint', how='left', suffixes=('', '_m'))
D['vis'] = np.where(D.rug, D.ts + 2 + D.secs, D.ts + 150)
D = D.sort_values('ts').reset_index(drop=True)
def norm_url(u):
    if not isinstance(u, str) or not u: return None
    u = u.strip().lower(); u = re.sub(r'^https?://(www\.)?', '', u); u = u.replace('twitter.com', 'x.com').rstrip('/')
    return u or None
def img_key(u):
    if not isinstance(u, str): return None
    m = re.search(r'/ipfs/([A-Za-z0-9]{40,70})', u)
    return m.group(1) if m else u
D['tw'] = D.twitter.map(norm_url) if 'twitter' in D else None
D['web'] = D.website.map(norm_url) if 'website' in D else None
D['imgk'] = D.image.map(img_key) if 'image' in D else None
D['desc_len'] = D.description.fillna('').str.len() if 'description' in D else 0
out = {k: [] for k in ('mt_img_prev_n', 'mt_img_prev_rug', 'mt_tw_prev_n', 'mt_tw_prev_rug', 'mt_web_prev_n', 'mt_sha_prev_n', 'mt_sha_prev_rug', 'mt_img_prev_creators')}
hist = {k: collections.defaultdict(list) for k in ('imgk', 'tw', 'web', 'img_sha')}
for r in D.itertuples():
    t0 = r.ts
    for k, a, b in (('imgk', 'mt_img_prev_n', 'mt_img_prev_rug'), ('tw', 'mt_tw_prev_n', 'mt_tw_prev_rug'), ('web', 'mt_web_prev_n', None), ('img_sha', 'mt_sha_prev_n', 'mt_sha_prev_rug')):
        v = getattr(r, k, None) if k in D.columns else None
        if v is None or (isinstance(v, float) and v != v):
            out[a].append(np.nan)
            if b: out[b].append(np.nan)
            if k == 'imgk': out['mt_img_prev_creators'].append(np.nan)
            continue
        h = [x for x in hist[k][v] if x[0] < t0 and x[0] >= t0 - 6 * 3600]
        out[a].append(len(h))
        if b: out[b].append(sum(1 for x in h if x[2] and x[1] < t0 + 1))
        if k == 'imgk': out['mt_img_prev_creators'].append(len({x[3] for x in h if x[3] != r.creator}))
        hist[k][v].append((t0, r.vis, r.rug, r.creator))
for k, v in out.items(): D[k] = v
D['mt_has_tw'] = D.tw.notna().astype(float); D['mt_has_web'] = D.web.notna().astype(float)
D['mt_has_tg'] = (D.telegram.fillna('').str.len() > 0).astype(float) if 'telegram' in D else 0.0
D['mt_ok'] = D['keys'].notna().astype(float) if 'keys' in D else 0.0
D['mt_n_keys'] = D['keys'].map(lambda x: len(x) if isinstance(x, list) else np.nan) if 'keys' in D else np.nan
D['mt_tw_is_status'] = D.tw.fillna('').str.contains('/status/').astype(float)
D['mt_desc_len'] = D.desc_len
D['mt_meta_ms_now'] = D.meta_ms if 'meta_ms' in D else np.nan
D['mt_img_bytes'] = D.img_bytes if 'img_bytes' in D else np.nan
D['mt_name_in_meta_eq'] = (D.name.str.lower() == D.name_m.fillna('').str.lower()).astype(float) if 'name_m' in D else np.nan
D['mt_createdon_pump'] = D.createdOn.fillna('').str.contains('pump.fun').astype(float) if 'createdOn' in D else np.nan
D['mt_has_createdon'] = D.createdOn.notna().astype(float) if 'createdOn' in D else np.nan
P = pd.DataFrame([json.loads(l) for l in open(f'{S}/pf_api.jsonl')]) if os.path.exists(f'{S}/pf_api.jsonl') else pd.DataFrame(columns=['mint'])
if len(P):
    P['pf_profile'] = (P.user_st == 200).astype(float)
    P['pf_followers'] = P.get('u_followers'); P['pf_has_x'] = P.get('u_x_username').notna().astype(float) if 'u_x_username' in P else np.nan
    P['pf_created_before50'] = P.get('cc_before'); P['pf_created_total_now'] = P.get('cc_count')
    P['pf_reply_count_now'] = P.get('c_reply_count')
    D = D.merge(P[['mint', 'pf_profile', 'pf_followers', 'pf_has_x', 'pf_created_before50', 'pf_created_total_now', 'pf_reply_count_now']], on='mint', how='left')
keep = ['mint'] + [c for c in D.columns if c.startswith('mt_') or c.startswith('pf_')]
D[keep].to_parquet(f'{S}/meta_feats.parquet'); print(D[keep].describe().T.round(2).to_string())
