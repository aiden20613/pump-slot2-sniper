"""Build the rug-memory research table from the bot's own launch export (pipeline/launches/<day>.parquet).

Outputs feats.parquet: mint, ts, day, order, keys (folded name / symbol), ret, secs, gap, crash30 and new causal inputs:
  fast rug memory, per key K in (nm = folded name, sy = folded symbol), at decision time td = ts + 1:
    K_n10/30/60      earlier same-key launches with ts in [ts - w, ts]
    K_rug10/30/60    of those, launches whose rug (ret < -0.4) is already visible: ts_j + 2 + secs_j < td
    K_rugsh60        K_rug60 / launches (60 min) whose result is visible (rug at exit, otherwise ts_j + 150)
    K_since_rug      minutes since the last visible same-key rug (visible time within 6 h), NaN if none
  cpf_*: the engine's 6 cp_* copy inputs recomputed on the folded name key (parity-checked on the ASCII key first).
Gap launches count as launches but never reveal a result (as in the engine).
"""
import glob, os, sys, time, unicodedata, re
import numpy as np, pandas as pd
sys.path.insert(0, "/root/aiden-bot/research/hotfix/ext/fac"); from facenv import CACHE, LFILES  # noqa: E402

OUT = CACHE
t0 = time.time()
def log(m): print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)

cols = ['mint', 'ts', 'name', 'symbol', 'ret', 'secs', 'gap', 'crash30', 'day',
        'cp_n_15m', 'cp_n_1h', 'cp_first_age_m', 'cp_best_1h', 'cp_ret_1h', 'cp_crash_1h']
D = pd.concat([pd.read_parquet(f, columns=cols) for f in LFILES],
              ignore_index=True)
D['order'] = np.arange(len(D))
D['recreated'] = D.mint.duplicated(keep='first')     # second appearance (engine saw it twice); dropped later like daily.py
log(f'rows {len(D)}')

# ---- homoglyph folding ----
CONF = {  # Cyrillic / Greek / other look-alikes -> Latin
    'а': 'a', 'в': 'b', 'е': 'e', 'ё': 'e', 'к': 'k', 'м': 'm', 'н': 'h', 'о': 'o', 'р': 'p', 'с': 'c', 'т': 't', 'у': 'y',
    'х': 'x', 'ѕ': 's', 'і': 'i', 'ї': 'i', 'ј': 'j', 'ԁ': 'd', 'ԛ': 'q', 'ԝ': 'w', 'ү': 'y', 'һ': 'h', 'ɡ': 'g', 'ӏ': 'l',
    'α': 'a', 'β': 'b', 'ε': 'e', 'η': 'n', 'ι': 'i', 'κ': 'k', 'ν': 'v', 'ο': 'o', 'ρ': 'p', 'τ': 't', 'υ': 'u', 'χ': 'x',
    'γ': 'y', 'μ': 'u', 'ω': 'w', 'ѵ': 'v', 'ɑ': 'a', 'ı': 'i', 'ȷ': 'j', 'ʀ': 'r', 'ᴀ': 'a', 'ʙ': 'b', 'ᴄ': 'c', 'ᴅ': 'd',
    'ᴇ': 'e', 'ɢ': 'g', 'ʜ': 'h', 'ɪ': 'i', 'ᴊ': 'j', 'ᴋ': 'k', 'ʟ': 'l', 'ᴍ': 'm', 'ɴ': 'n', 'ᴏ': 'o', 'ᴘ': 'p', 'ꜱ': 's',
    'ᴛ': 't', 'ᴜ': 'u', 'ᴠ': 'v', 'ᴡ': 'w', 'ʏ': 'y', 'ᴢ': 'z', 'ø': 'o', 'ł': 'l', 'đ': 'd', 'ð': 'd', 'þ': 'p', 'ß': 'ss',
    'æ': 'ae', 'œ': 'oe', '０': '0'}
def fold(s):
    if s is None: return ''
    s = unicodedata.normalize('NFKC', str(s)).lower()            # fullwidth, math bold/italic, ligatures -> plain
    s = ''.join(CONF.get(c, c) for c in s)
    s = ''.join(c for c in unicodedata.normalize('NFKD', s) if not unicodedata.combining(c))  # accents off
    s = ''.join(CONF.get(c, c) for c in s)
    return ''.join(c for c in s if c.isalnum())
def ascii_key(s):  # the engine's cp key: lowercase, keep [a-z0-9]
    return ''.join(c for c in str(s or '').lower() if ('a' <= c <= 'z') or ('0' <= c <= '9'))

D['k_nm'] = D.name.map(fold); D['k_sy'] = D.symbol.map(fold); D['k_cp'] = D.name.map(ascii_key)
log(f'keys done; folded name differs from ascii key on {(D.k_nm != D.k_cp).mean()*100:.2f}% of launches')
assert fold('thаnkyoumеmеcoins') == 'thankyoumemecoins'

ts = D.ts.to_numpy(np.int64); secs = D.secs.fillna(0).to_numpy(float); ret = D.ret.to_numpy(float)
gap = D.gap.fillna(False).to_numpy(bool)
isrug = (ret < -0.4) & ~gap & ~np.isnan(ret)
vis_rug = np.where(isrug, ts + 2 + secs, np.inf)                          # rug becomes visible at its exit
vis_res = np.where(gap | np.isnan(ret), np.inf, np.where(isrug, ts + 2 + secs, ts + 150.0))  # any result visible

def group_iter(key):
    k = D[key].to_numpy(object)
    idx = np.argsort(D.order.to_numpy())  # rows are already in output order; keep it (ties by order)
    g = pd.Series(np.arange(len(D))).groupby(k)
    for kk, ix in g.groups.items():
        if kk == '' or len(ix) < 2: continue
        yield np.asarray(sorted(ix, key=lambda i: (ts[i], i)))

def fast_mem(key, p):
    n = len(D); out = {f'{p}_{c}': np.zeros(n) for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60')}
    out[f'{p}_rugsh60'] = np.full(n, np.nan); out[f'{p}_since_rug'] = np.full(n, np.nan)
    for ix in group_iter(key):
        t = ts[ix]; vr = vis_rug[ix]; vs = vis_res[ix]
        for a in range(1, len(ix)):
            i = ix[a]; ti = t[a]; td = ti + 1
            lo6 = np.searchsorted(t, ti - 21600, 'left')
            prev_t = t[lo6:a]; prev_vr = vr[lo6:a]; prev_vs = vs[lo6:a]
            for w in (10, 30, 60):
                m = prev_t >= ti - w * 60
                out[f'{p}_n{w}'][i] = m.sum()
                out[f'{p}_rug{w}'][i] = (m & (prev_vr < td)).sum()
            m60 = prev_t >= ti - 3600
            nres = (m60 & (prev_vs < td)).sum()
            if nres: out[f'{p}_rugsh60'][i] = out[f'{p}_rug60'][i] / nres
            v = prev_vr[prev_vr < td]
            if len(v): out[f'{p}_since_rug'][i] = (td - v.max()) / 60.0
    return out

def cp_feats(key, p):
    """the engine's cp_feats for the 6 copy inputs, on key column `key` (gap launches: seen, never revealed)."""
    n = len(D)
    o = {f'{p}_n_15m': np.zeros(n), f'{p}_n_1h': np.zeros(n), f'{p}_first_age_m': np.zeros(n),
         f'{p}_best_1h': np.full(n, np.nan), f'{p}_ret_1h': np.full(n, np.nan), f'{p}_crash_1h': np.full(n, np.nan)}
    r1 = np.clip(ret, -1, 1)
    rt = np.where(gap | np.isnan(ret), np.inf, ts + 150.0)
    keys = D[key].to_numpy(object)
    empty = keys == ''
    for c in o:
        if c.endswith(('n_15m', 'n_1h', 'first_age_m')): o[c][empty] = np.nan
    g = pd.Series(np.arange(n)).groupby(keys)
    for kk, ix in g.groups.items():
        if kk == '' or len(ix) < 2: continue
        ix = np.asarray(sorted(ix, key=lambda i: (ts[i], i))); t = ts[ix]; rti = rt[ix]; rr = r1[ix]
        for a in range(1, len(ix)):
            i = ix[a]; ti = t[a]
            lo = np.searchsorted(t, ti - 86400, 'right'); pt = t[lo:a]
            o[f'{p}_n_15m'][i] = (pt > ti - 900).sum(); o[f'{p}_n_1h'][i] = (pt > ti - 3600).sum()
            o[f'{p}_first_age_m'][i] = (ti - pt.min()) / 60.0 if len(pt) else 0.0
            # results revealed in (t-3600, t] (rt = ts + 150 <= t: only earlier launches)
            lo1 = np.searchsorted(t, ti - 3751, 'right')
            m = (rti[lo1:a] > ti - 3600) & (rti[lo1:a] <= ti)
            if m.any():
                rs = rr[lo1:a][m]; o[f'{p}_best_1h'][i] = rs.max()
                if len(rs) >= 2:
                    o[f'{p}_ret_1h'][i] = rs.mean(); o[f'{p}_crash_1h'][i] = (rs < -0.4).mean()
    return o

# parity: recompute cp_* on the engine's ASCII key and compare with the stored inputs
par = cp_feats('k_cp', 'cpx')
ok = ~D.recreated.to_numpy()
for c in ('n_15m', 'n_1h', 'first_age_m', 'best_1h', 'ret_1h', 'crash_1h'):
    a = par[f'cpx_{c}'][ok]; b = D[f'cp_{c}'].to_numpy(float)[ok]
    eq = np.isclose(a, b, atol=1e-6, equal_nan=True)
    log(f'parity cp_{c}: {eq.mean()*100:.3f}% equal')
del par
F = cp_feats('k_nm', 'cpf'); log('cpf done')
for key, p in (('k_nm', 'nm'), ('k_sy', 'sy')):
    F.update(fast_mem(key, p)); log(f'fast memory {p} done')
X = pd.concat([D[['mint', 'ts', 'day', 'order', 'recreated', 'name', 'symbol', 'k_nm', 'k_sy', 'ret', 'secs', 'gap', 'crash30']],
               pd.DataFrame(F)], axis=1)
X['vis_rug'] = vis_rug
X.to_parquet(f'{OUT}/feats.parquet')
log(f'wrote feats.parquet {X.shape}')
for c in ('nm_rug10', 'nm_rug60', 'sy_rug60', 'nm_n10'):
    log(f'{c}: share > 0 {(X[c] > 0).mean()*100:.2f}%')
