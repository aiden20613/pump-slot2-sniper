"""Recorder-based signals (B1-B4) for every real live trade opened in the recorder window.
Causal = the recorder had the data before our buy was sent (sent_ms). 'later' = the data arrived after the buy (usable only for a
'sell right after buying' rule). Earlier launches count only once their data was fetched (recv + t_done) before our buy; an earlier
launch counts as a rug only once its rug was visible (ts + 2 + secs, ret < -0.4 from the paper engine's data/outcomes.jsonl).
-> scratch/protect/rec.parquet (one row per live trade in the window), rec_cov.txt"""
import json, gzip, os, re, numpy as np, pandas as pd
P = '/root/.hermes/cache/scratch/protect'; RD = '/root/aiden-bot/data-rugrec'
DAYS = ['2026-11-28', '2026-11-29', '2026-11-30']
def rows(name):
    for d in DAYS:
        f = f'{RD}/{d}/{name}.jsonl'
        fh = gzip.open(f + '.gz', 'rt') if os.path.exists(f + '.gz') else open(f)
        with fh:
            for l in fh:
                try: yield json.loads(l)
                except Exception: pass  # last line of a live file may be partial
C = pd.DataFrame([dict(mint=r['mint'], ts=r['ts'], recv=r['recv_us'] / 1e6, creator=r['creator'], user=r.get('user'), curve=r.get('bonding_curve'),
                       name=r.get('name')) for r in rows('creates')]).drop_duplicates('mint')
REC0 = C.recv.min()
print('creates', len(C), 'from', pd.Timestamp(REC0, unit='s'), 'to', pd.Timestamp(C.recv.max(), unit='s'))
# outcomes of every launch (paper engine), rug visibility
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    r = json.loads(l)
    if r['ts'] >= REC0 - 90000: O[r['mint']] = r
C['ret'] = C.mint.map(lambda m: O.get(m, {}).get('ret')).astype(float)
C['secs'] = C.mint.map(lambda m: O.get(m, {}).get('secs')).astype(float)
C['gap'] = C.mint.map(lambda m: O.get(m, {}).get('gap', False)).fillna(False).astype(bool)
C['rug'] = (C.ret < -0.4) & ~C.gap
C['vis_rug'] = np.where(C.rug, C.ts + 2 + C.secs.fillna(0), np.inf)
print('outcome coverage of creates', C.ret.notna().mean())
C['day'] = pd.to_datetime(C.ts, unit='s', utc=True).dt.strftime('%Y-%m-%d')
print(C.groupby('day').ret.apply(lambda s: s.notna().mean()).round(3).to_dict(), 'non-pump suffix share', (~C.mint.str.endswith('pump')).mean())
cidx = C.set_index('mint')
# ---- metadata: image hashes + links (first successful fetch), availability = recv + fetch done
def norm(u):
    if not isinstance(u, str): return ''
    u = u.strip().lower()
    u = re.sub(r'^[a-z]+://', '', u); u = re.sub(r'^(www\.|mobile\.)', '', u); u = u.replace('twitter.com/', 'x.com/')
    u = u.split('?')[0].split('#')[0].rstrip('/')
    return u if len(u) > 4 else ''
M = {}
for r in rows('meta'):
    m = r['mint']
    if not r.get('ok'): continue
    js = [f for f in r.get('fetches', []) if f.get('what') == 'json' and f.get('ok')]
    tj = (js[0]['t_req_s'] + js[0].get('lat_ms', 0) / 1000) if js else r.get('t_done_s')
    e = M.setdefault(m, {})
    if 'tj' not in e:
        e.update(tj=tj, tw=norm(r.get('twitter')), web=norm(r.get('website')), tg=norm(r.get('telegram')))
    if r.get('img_sha256') and 'sha' not in e:
        e.update(sha=r['img_sha256'], dh=r.get('img_dhash'), ti=r.get('t_done_s'))
MM = pd.DataFrame.from_dict(M, orient='index'); MM.index.name = 'mint'; MM = MM.reset_index()
MM = MM.merge(C[['mint', 'recv', 'ts', 'rug', 'vis_rug']], on='mint')
MM['aj'] = MM.recv + MM.tj; MM['ai'] = MM.recv + MM.ti
print('meta ok', len(MM), 'with image', MM.sha.notna().sum())
# ---- funding (busy launches)
FU = {}
for r in rows('funding'):
    FU.setdefault(r['mint'], []).append(r)
# ---- moves txs (busy launches)
MV = {}
for r in rows('moves'):
    if r.get('kind') != 'tx' or not r.get('ok', True): continue
    c = r.get('call') or {}
    MV.setdefault(r['mint'], []).append(dict(slot=r.get('slot'), slot_rel=r.get('slot_rel'), t=c.get('t_req_s', np.nan) + c.get('lat_ms', 0) / 1000,
                                             xf=r.get('xf') or [], signer=r.get('signer'), sig=r.get('sig'), pump=r.get('pump')))
S1 = {r['mint']: r for r in rows('slot1')}
# ---- live trades in the window
T = pd.read_parquet(f'{P}/trades.parquet'); T = T[T.opened >= REC0].copy().reset_index(drop=True)
T = T.merge(C[['mint', 'recv', 'ts', 'curve']].rename(columns={'ts': 'cts'}), on='mint', how='left')
T['dec'] = T.sent_ms / 1000.0
T['t_dec'] = T.dec - T.recv
print('window trades', len(T), 'with create row', T.recv.notna().mean(), 't_dec median', T.t_dec.median())
# indexes for prior history
MMs = MM.sort_values('ai')
sha_ai = MMs.dropna(subset=['sha'])
def hx(h):
    try: return int(h, 16)
    except Exception: return -1
dharr = np.array([max(hx(h), 0) for h in sha_ai.dh.fillna('')], dtype=np.uint64)
pc = np.array([bin(int(x)).count('1') for x in dharr]) if len(dharr) else np.array([])
okdh = (pc >= 4) & (pc <= 60) & (np.array([h != '' and h is not None for h in sha_ai.dh.fillna('')]))
ai_arr = sha_ai.ai.to_numpy(); ts_arr = sha_ai.ts.to_numpy(float); rugv = sha_ai.vis_rug.to_numpy(float); sh_arr = sha_ai.sha.to_numpy(object)
mint_arr = sha_ai.mint.to_numpy(object)
POP = np.array([bin(i).count('1') for i in range(256)], dtype=np.uint8)
def ham(a, b):
    x = (a ^ b).view(np.uint8).reshape(-1, 8); return POP[x].sum(1)
LINK = {}
for k in ('tw', 'web', 'tg'):
    d = MM[MM[k].fillna('') != ''][['mint', k, 'aj', 'ts', 'vis_rug']]
    LINK[k] = {kk: g.sort_values('aj') for kk, g in d.groupby(k)}
cre = C[['creator', 'ts', 'recv', 'mint', 'vis_rug']].sort_values('ts')
CRE = {k: g for k, g in cre.groupby('creator')}
out = []
for r in T.itertuples():
    o = dict(id=r.id)
    me = M.get(r.mint, {}); dec = r.dec
    o['has_meta'] = bool(me); o['img_t'] = me.get('ti'); o['json_t'] = me.get('tj')
    o['img_causal'] = me.get('ti') is not None and me.get('ti') == me.get('ti') and r.recv + me['ti'] <= dec
    o['json_causal'] = me.get('tj') is not None and r.recv + me['tj'] <= dec
    # B1 image reuse / B2 links among earlier launches known before cutoff time ct: 'c' = our buy (causal), 'l' = when our own data arrived (if later)
    for suf, ct_img, ct_js in (('', dec, dec), ('_l', max(dec, r.recv + (me.get('ti') if me.get('ti') == me.get('ti') and me.get('ti') is not None else 0)),
                                                    max(dec, r.recv + (me.get('tj') if me.get('tj') is not None else 0)))):
        for hrs in (6, 24):
            o[f'img_any{hrs}{suf}'] = o[f'img_rug{hrs}{suf}'] = np.nan
        if me.get('sha'):
            hi = np.searchsorted(ai_arr, ct_img, 'left')
            sel = np.arange(hi)
            sel = sel[(mint_arr[sel] != r.mint)]
            same = sh_arr[sel] == me['sha']
            md = hx(me.get('dh') or '')
            if md >= 0 and 4 <= bin(md).count('1') <= 60:
                near = okdh[sel] & (ham(dharr[sel], np.array([md], dtype=np.uint64)) <= 6)
                same = same | near
            for hrs in (6, 24):
                w = same & (ts_arr[sel] >= ct_img - hrs * 3600)
                o[f'img_any{hrs}{suf}'] = int(w.sum()); o[f'img_rug{hrs}{suf}'] = int((w & (rugv[sel] < ct_img)).sum())
        for k in ('tw', 'web', 'tg'):
            v = me.get(k) or ''
            o[f'{k}_set'] = v != ''
            if v:
                g = LINK[k].get(v); g = g[(g.mint != r.mint) & (g.aj < ct_js)] if g is not None else None
                o[f'{k}_any{suf}'] = 0 if g is None else int((g.ts >= ct_js - 86400).sum())
                o[f'{k}_rug{suf}'] = 0 if g is None else int(((g.ts >= ct_js - 86400) & (g.vis_rug < ct_js)).sum())
            else:
                o[f'{k}_any{suf}'] = o[f'{k}_rug{suf}'] = 0
    # B3 funding: causal row = last row finished before our buy; late = final row
    fl = sorted(FU.get(r.mint, []), key=lambda x: x.get('t_done_s', 99))
    o['busy_rec'] = bool(S1.get(r.mint, {}).get('busy')); o['has_fund'] = bool(fl)
    def fset(x, p):
        o[f'{p}_ok'] = bool(x)
        if not x: return
        o[f'{p}_t'] = x.get('t_done_s'); o[f'{p}_found'] = x.get('funder') is not None
        o[f'{p}_s_before'] = x.get('funded_s_before'); o[f'{p}_sol'] = x.get('fund_sol'); o[f'{p}_lastage'] = x.get('creator_last_tx_age_s')
        o[f'{p}_nprior'] = x.get('creator_n_prior'); o[f'{p}_fcre'] = x.get('funder_created_before'); o[f'{p}_fbusy'] = x.get('funder_busy_created_before')
        o[f'{p}_ffunded'] = x.get('funder_funded_creators_before')
        f = x.get('funder'); n = 0; nr = 0
        if f and f in CRE:
            g = CRE[f]; g = g[(g.mint != r.mint) & (g.recv < dec) & (g.ts >= dec - 86400)]
            n = len(g); nr = int((g.vis_rug < dec).sum())
        o[f'{p}_fcre_rec'] = n; o[f'{p}_frug'] = nr
    fc = [x for x in fl if x.get('ok') and r.recv + x.get('t_done_s', 99) <= dec]
    fset(fc[-1] if fc else None, 'fc')
    ff = [x for x in fl if x.get('ok')]
    fset(([x for x in ff if x.get('final')] or ff or [None])[-1], 'fl')
    # B4 moves: transfers of the token outside the curve (src or dst not the bonding curve), with availability time
    mv = MV.get(r.mint, [])
    o['has_moves'] = bool(mv)
    xs = []
    for t in mv:
        for f in t['xf']:
            src = f.get('src') or f.get('auth'); dst = f.get('dst')
            if not src or not dst or src == dst or (f.get('amt') or 0) <= 0: continue
            if src == r.curve or dst == r.curve: continue
            xs.append(dict(slot=t['slot'], t=t['t'], src=src, dst=dst, amt=f['amt'], sig=t['sig']))
    o['xfers'] = json.dumps(xs)
    o['moves_first_t'] = min([t['t'] for t in mv], default=np.nan)
    out.append(o)
R = T.merge(pd.DataFrame(out), on='id')
R.to_parquet(f'{P}/rec.parquet')
print('rows', len(R))
print(R[['has_meta', 'img_causal', 'json_causal', 'busy_rec', 'has_fund', 'fc_ok', 'fl_ok', 'has_moves']].mean().round(3))
print('t_dec quantiles', R.t_dec.quantile([.1, .5, .9]).round(3).to_dict(), 'img_t q', R.img_t.quantile([.1, .5, .9]).round(3).to_dict(),
      'json_t q', R.json_t.quantile([.1, .5, .9]).round(3).to_dict(), 'moves first t', R.moves_first_t.quantile([.1, .5, .9]).round(3).to_dict())
