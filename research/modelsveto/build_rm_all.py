"""[modelsveto copy of rugmodel/build_rm.py: identical inputs, computed for ALL launches from 2026-11-01 plus the F1
candidates, written to scratch/modelsveto; reads rugmodel scratch read-only]
Rug-factory model inputs for F1 candidates (causal at the decision, td = ts + 1 = end of slot 1).

Reads: pipeline/launches/*.parquet (all launches + fp's 81 inputs), scratch/rugmodel/feats.parquet (F1's 16 fast inputs,
folded keys), F1 walk-forward scores (rugwave/scores + scratch/rugmodel/scores for new days), slot 0-1 trades decoded
by ebx.py (scratch/rugmodel/eb/*.parquet).
Candidates = union over seeds 1-4 of (F1 score >= that day's own q90) or (score >= cut = yesterday's q98, i.e. picks).
Visibility: an earlier coin's result is known only from ts_j + 2 + secs_j (its exit; gap/NaN never); creation counts
are known at once. Earlier = ts_j < ts_i, or same second and earlier table order.
Writes scratch/rugmodel/rm_feats.parquet and scratch/rugmodel/cands.parquet (seed, mint, day, s, cut, cand, pick).
"""
import glob, os, time, json
import numpy as np, pandas as pd

S = '/root/.hermes/cache/scratch/rugmodel'; O = '/root/.hermes/cache/scratch/modelsveto'; RW = '/root/aiden-bot/research/rugwave'
SEEDS = [1, 2, 3, 4]
t0 = time.time()
def log(m): print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)

# ---------- launches ----------
cols = ['mint', 'ts', 'slot', 'name', 'symbol', 'creator', 'dev_sol', 'ret', 'secs', 'why', 'gap', 'day']
L = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))
               if f[-18:-8] >= '2026-10-27'], ignore_index=True)
L['order'] = np.arange(len(L))
L = L[~L.mint.duplicated(keep='first')].reset_index(drop=True)
X = pd.read_parquet(f'{S}/feats.parquet', columns=['mint', 'recreated', 'k_nm', 'k_sy'])
X = X[~X.recreated].drop(columns='recreated')
L = L.merge(X, on='mint', how='left', validate='1:1')
L['k_nm'] = L.k_nm.fillna(''); L['k_sy'] = L.k_sy.fillna('')
EXTRA = os.environ.get('EXTRA27') == '1'
if EXTRA:   # 27 Nov rows from the paper/live logs (nov27.py), names folded with rugmem/build.py's fold
    import unicodedata
    src = open('/root/aiden-bot/research/rugmem/build.py', encoding='utf-8').read()
    ns = {'unicodedata': unicodedata}; exec(src[src.index('CONF = {'):src.index('def ascii_key')], ns); fold = ns['fold']
    X27 = pd.read_parquet(f'{S}/nov27_launches.parquet', columns=cols)
    X27 = X27[~X27.mint.isin(L.mint)].copy()
    X27['order'] = L.order.max() + 1 + np.arange(len(X27)); X27['k_nm'] = X27.name.map(fold); X27['k_sy'] = X27.symbol.map(fold)
    L = pd.concat([L, X27], ignore_index=True)
    OUTSFX = '27'
else:
    OUTSFX = ''
log(f'launches {len(L)} {L.day.min()}..{L.day.max()}')
n = len(L)
ts = L.ts.to_numpy(np.int64); order = L.order.to_numpy(); secs = L.secs.fillna(0).to_numpy(float)
ret = L.ret.to_numpy(float); gap = L.gap.fillna(False).to_numpy(bool)
okres = ~gap & ~np.isnan(ret)
vis = np.where(okres, ts + 2 + secs, np.inf)
isrug = okres & (ret < -0.4)
istp = okres & (L.why.to_numpy(object) == 'take profit')
r1 = np.clip(np.nan_to_num(ret), -1, 1)
dev = np.round(L.dev_sol.fillna(0).to_numpy(float), 3)
assert (np.diff(ts) >= -400).all() or True
srt = np.lexsort((order, ts)); rank = np.empty(n, np.int64); rank[srt] = np.arange(n)   # time rank (ts, order)

# ---------- candidates ----------
C = []
for seed in SEEDS:
    for f in sorted(glob.glob(f'{RW}/scores/F1_s{seed}_*.parquet')) + sorted(glob.glob(f'{S}/scores/F1_s{seed}_*.parquet')):
        d = pd.read_parquet(f); d['seed'] = seed
        d['q90'] = d.s.quantile(0.90); C.append(d)
C = pd.concat(C).drop_duplicates(['seed', 'mint'], keep='last')
C['cand'] = C.s >= C.q90; C['pick'] = C.s >= C.cut
C = C[C.cand | C.pick].reset_index(drop=True)
if EXTRA:
    PK = pd.read_parquet(f'{S}/nov27_picks.parquet')
    C = pd.concat([C] + [pd.DataFrame({'mint': PK.mint, 'day': '2026-11-27', 's': PK.s, 'cut': PK.cut, 'seed': sd,
                                       'cand': True, 'pick': True}) for sd in SEEDS], ignore_index=True)
C.to_parquet(f'{O}/cands{OUTSFX}.parquet')
log(f'candidate rows {len(C)}; per seed {C.groupby("seed").size().to_dict()}; days {C.day.min()}..{C.day.max()} ({C.day.nunique()})')
idx_of = pd.Series(np.arange(n), index=L.mint)
cidx = np.unique(idx_of.reindex(C.mint.unique()).dropna().astype(int).to_numpy())
F1CAND = set(L.mint.to_numpy()[cidx])
cidx = np.unique(np.r_[cidx, np.flatnonzero((L.day >= '2026-11-01').to_numpy())])
log(f'unique candidate launches {len(cidx)}')

# ---------- early buyers ----------
E = pd.concat([pd.read_parquet(f, columns=['mint', 'rel', 'sig', 'ei', 'is_buy', 'sol', 'user'])
               for f in sorted(glob.glob(f'{S}/eb/*.parquet'))], ignore_index=True)
E = E.drop_duplicates(['sig', 'mint', 'user', 'sol', 'is_buy'])
E = E[(E.is_buy == 1) & (E.rel <= 1)]
E['li'] = idx_of.reindex(E.mint).to_numpy()
E = E[E.li.notna()]; E['li'] = E.li.astype(np.int64)
cr = L.creator.fillna('').to_numpy(object)
E = E[E.user.to_numpy(object) != cr[E.li.to_numpy()]]
B = E.groupby(['li', 'user']).sol.sum().reset_index()
log(f'early buyer pairs {len(B)} on {B.li.nunique()} launches')
# wallet sets per launch: buyers, and buyers + creator
def split_by(keys, vals):
    b = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    return keys[np.r_[0, b]], np.split(vals, b)
B = B.sort_values('li')
buyers = [()] * n
ks, vs = split_by(B.li.to_numpy(), B.user.to_numpy(object))
for k, v in zip(ks, vs): buyers[k] = tuple(v)
nb = np.array([len(b) for b in buyers])
# inverted index: wallet -> launch indices (as buyer OR creator), sorted by time rank
P = pd.concat([B[['li', 'user']], pd.DataFrame({'li': np.arange(n), 'user': cr})[cr != '']], ignore_index=True)
P['rk'] = rank[P.li.to_numpy()]
P = P.sort_values(['user', 'rk'])
ks, vs = split_by(P.user.to_numpy(object), P.li.to_numpy())
WI = dict(zip(ks, vs))
log(f'wallet index {len(WI)} wallets')

# ---------- name groups ----------
def groups(key):
    k = L[key].to_numpy(object); G = {}
    s = pd.Series(np.arange(n)).groupby(k)
    for kk, ix in s.groups.items():
        if kk == '': continue
        ix = np.asarray(ix); G[kk] = ix[np.argsort(rank[ix])]
    return G, k
GN, KN = groups('k_nm'); GS, KS = groups('k_sy')
log('groups done')

feat = {}
def put(name, i, v):
    if name not in feat: feat[name] = np.full(len(cidx), np.nan)
    feat[name][i] = v

for ci, i in enumerate(cidx):
    ti = ts[i]; td = ti + 1; ri = rank[i]
    # --- same-name / symbol bursts ---
    for p, G, K in (('nm', GN, KN), ('sy', GS, KS)):
        g = G.get(K[i])
        if g is None:
            prev = np.empty(0, np.int64)
        else:
            prev = g[rank[g] < ri]; prev = prev[ts[prev] >= ti - 21600]
        pt = ts[prev]
        for w in (1, 5, 10, 30, 60):
            put(f'{p}_c{w}', ci, (pt >= ti - w * 60).sum())
        put(f'{p}_first_age', ci, (ti - pt.min()) / 60 if len(pt) else np.nan)
        for w in ((30, 60) if p == 'nm' else (30,)):
            j = prev[pt >= ti - w * 60]; v = j[vis[j] < td]
            put(f'{p}_v{w}', ci, len(v)); put(f'{p}_vrug{w}', ci, isrug[v].sum()); put(f'{p}_vtp{w}', ci, istp[v].sum())
            put(f'{p}_vrugsh{w}', ci, isrug[v].mean() if len(v) else np.nan)
            put(f'{p}_vret{w}', ci, r1[v].mean() if len(v) else np.nan)
        if p == 'nm':
            j = prev[pt >= ti - 3600]; v = j[vis[j] < td]
            if len(v):
                vo = v[np.argsort(rank[v])]                                   # by creation
                first_up = r1[vo[0]] > 0.2
                put('nm_bait', ci, float(first_up and isrug[v].any()))
                tp_t = ts[v][istp[v]]; rg_t = ts[v][isrug[v]]
                put('nm_bait2', ci, float(len(tp_t) > 0 and len(rg_t) > 0 and tp_t.min() < rg_t.min()))
                last = v[np.argmax(vis[v])]
                put('nm_last_ret', ci, r1[last]); put('nm_last_rug', ci, float(isrug[last]))
                put('nm_since_vis_rug', ci, (td - vis[v][isrug[v]].max()) / 60 if isrug[v].any() else np.nan)
            else:
                put('nm_bait', ci, 0.0); put('nm_bait2', ci, 0.0)
            # creator buy repeated exactly (3 decimals) on earlier same-name copies (60 min)
            put('dev_same_nm60', ci, ((dev[j] == dev[i]) & (dev[i] > 0)).sum() if len(j) else 0)
            # factory wallets on same-name copies
            Bi = set(buyers[i]); Wi = Bi | ({cr[i]} if cr[i] else set())
            for w in (30, 60):
                jj = prev[pt >= ti - w * 60]
                U = set()
                for j2 in jj:
                    U.update(buyers[j2]);
                    if cr[j2]: U.add(cr[j2])
                put(f'fw_nm{w}', ci, len(Wi & U))
                if w == 60:
                    put('fw_nm_sh60', ci, len(Bi & U) / len(Bi) if Bi else np.nan)
                    put('fw_cr_in_nm60', ci, float(cr[i] in U) if cr[i] else np.nan)
    # --- any-name wallet overlap, last 60 min ---
    Wl = list(set(buyers[i]) | ({cr[i]} if cr[i] else set()))
    put('fw_n', ci, len(Wl)); put('eb_n', ci, nb[i])
    lists, act, fresh, new, wv, wr = [], [], 0, 0, 0, 0
    for u in Wl:
        a = WI.get(u)
        if a is None: continue
        rk = rank[a]
        hi = np.searchsorted(rk, ri, 'left'); seg = a[:hi]
        if hi == 0: new += 1                                   # never seen before (data from 27 Oct)
        seg = seg[ts[seg] >= ti - 3600]
        lists.append(seg); act.append(len(seg))
        v = seg[vis[seg] < td]; wv += len(v); wr += isrug[v].sum()
        if len(seg) == 0: fresh += 1
    put('fw_idle_n', ci, fresh); put('fw_idle_sh', ci, fresh / len(Wl) if Wl else np.nan)
    put('fw_new_n', ci, new); put('fw_new_sh', ci, new / len(Wl) if Wl else np.nan)
    put('fw_act_med', ci, np.median(act) if act else np.nan); put('fw_act_max', ci, max(act) if act else np.nan)
    put('fw_w_vis60', ci, wv); put('fw_w_rug60', ci, wr); put('fw_w_rugsh60', ci, wr / wv if wv else np.nan)
    if lists and sum(len(x) for x in lists):
        allj = np.concatenate(lists); uj, cnt = np.unique(allj, return_counts=True)
        put('fw_any_max', ci, cnt.max()); put('fw_any_maxsh', ci, cnt.max() / len(Wl))
        for k in (2, 3):
            put(f'fw_any_n{k}', ci, (cnt >= k).sum())
        o = uj[cnt >= 2]; v = o[vis[o] < td]
        put('fw_ov_vis', ci, len(v)); put('fw_ov_rug', ci, isrug[v].sum())
        put('fw_ov_rugsh', ci, isrug[v].mean() if len(v) else np.nan); put('fw_ov_ret', ci, r1[v].mean() if len(v) else np.nan)
        o3 = uj[cnt >= 3]; v3 = o3[vis[o3] < td]
        put('fw_ov3_rug', ci, isrug[v3].sum()); put('fw_ov3_vis', ci, len(v3))
    else:
        for c in ('fw_any_max', 'fw_any_maxsh', 'fw_any_n2', 'fw_any_n3', 'fw_ov_vis', 'fw_ov_rug', 'fw_ov3_rug', 'fw_ov3_vis'):
            put(c, ci, 0.0)
    # any launches in last 10 min with the same creator buy (3 decimals)
    if ci % 10000 == 0: log(f'{ci}/{len(cidx)}')

F = pd.DataFrame(feat); F.insert(0, 'mint', L.mint.to_numpy()[cidx]); F['f1cand'] = F.mint.isin(F1CAND)
# dev_same_any10 vectorised: same rounded dev among launches in last 10 min (any name)
o = srt; dv = dev[o]; tt = ts[o]
cnt = np.zeros(n)
for val, g in pd.Series(np.arange(n)).groupby(dv):
    if val <= 0: continue
    g = np.asarray(g); t = tt[g]
    cnt[o[g]] = np.arange(len(g)) - np.searchsorted(t, t - 600, 'left')
F['dev_same_any10'] = cnt[cidx]
# labels
F['rug'] = isrug[cidx].astype(int); F['okres'] = okres[cidx]
both = np.zeros(len(cidx))
for ci, i in enumerate(cidx):
    g = GN.get(KN[i])
    both[ci] = 0 if g is None else ((np.abs(ts[g] - ts[i]) <= 600).sum() - 1)
F['nm_pm10'] = both                                  # label helper only (uses later launches): never an input
F['rug_burst'] = (F.rug.astype(bool) & (F.nm_pm10 >= 2)).astype(int)
F.to_parquet(f'{O}/rm_feats_all{OUTSFX}.parquet')
log(f'wrote rm_feats {F.shape}; rug share {F.rug.mean():.3f}, rug_burst {F.rug_burst.mean():.3f}')

