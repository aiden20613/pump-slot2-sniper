"""New CAUSAL factory inputs (known at end of slot 1, td = ts + 1) for every launch. Results of earlier launches become visible at
labels.vis (rug: ts + 2 + secs = its exit; else ts + 150; gap/no result: never). Factory label = study type F1/F2 (hindsight, known by the
dump = before the rug's exit time).
 fw_*  early (slot 0-1, non-creator buyer) wallets' history of FACTORY rugs: fw_frugs, fw_with_frug, fw_frugshare, fw_orugshare, fw_known
 mk_*  market: share of results visible in the last 15/60 min that are factory rugs / any rug (n >= 20), factory rugs visible last 60 min
 nmf_/syf_  same folded name / symbol: factory rugs visible in the last 60 min, minutes since the last one (<= 6 h)
 mb_*  multi-wallet buy txs (>= 2 distinct buyer wallets in one tx, slot 0-1): wallets, txs, share of buyers, share of SOL,
       outer program id + factory share of earlier launches (visible, last 6 h, n >= 20) using the same outer program for multi-buys
 pr_*  wallet PAIR co-occurrence (first 40 slot 0-1 buyer wallets): pairs seen together in an earlier launch (ts < ts), max count,
       pairs / wallets seen together in an earlier visible FACTORY rug
 x_payer_is_creator (create tx fee payer == creator)
-> F/feats2.parquet (mid, mint + inputs)
"""
import glob, json, sys, collections, heapq, time
import numpy as np, pandas as pd
sys.path.insert(0, "/root/aiden-bot/research/nonsol-newmodels/fac"); from facenv import CACHE, LFILES  # noqa: E402
F = CACHE
t0 = time.time()
def log(m): print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
Lb = pd.read_parquet(f'{F}/labels.parquet', columns=['mid', 'mint', 'ts', 'day', 'rug', 'fac', 'vis'])
assert (Lb.mid.to_numpy() == np.arange(len(Lb))).all()
n = len(Lb); ts = Lb.ts.to_numpy(np.int64).astype(float); vis = Lb.vis.to_numpy(float)
fac = (Lb.fac.to_numpy() == 1); rug = Lb.rug.to_numpy(bool) & np.isfinite(vis); orug = rug & ~fac
td = ts + 1
cre = pd.concat([pd.read_parquet(f, columns=['mint', 'creator']) for f in LFILES]).drop_duplicates('mint')
crm = Lb[['mint']].merge(cre, on='mint', how='left').creator.to_numpy(object)
Out = pd.DataFrame({'mid': Lb.mid, 'mint': Lb.mint})
# ---------------- market memory
order_v = np.argsort(vis, kind='stable'); vv = vis[order_v]; fin = np.isfinite(vv)
vv = vv[fin]; ov = order_v[fin]
cf = np.concatenate([[0], np.cumsum(fac[ov])]); cr_ = np.concatenate([[0], np.cumsum(rug[ov])])
hi = np.searchsorted(vv, td, 'left')
for w in (15, 60):
    lo = np.searchsorted(vv, td - w * 60, 'left'); nn = hi - lo
    Out[f'mk_fac{w}'] = np.where(nn >= 20, (cf[hi] - cf[lo]) / np.maximum(nn, 1), np.nan)
    Out[f'mk_rug{w}'] = np.where(nn >= 20, (cr_[hi] - cr_[lo]) / np.maximum(nn, 1), np.nan)
    if w == 60: Out['mk_facn60'] = cf[hi] - cf[lo]
log('market memory done')
# ---------------- same name / symbol factory memory
K = pd.read_parquet(f'{F}/feats.parquet', columns=['mint', 'recreated', 'k_nm', 'k_sy'])
K = K[~K.recreated].drop(columns='recreated')
K = Lb[['mid', 'mint']].merge(K, on='mint', how='left')
for key, p in (('k_nm', 'nmf'), ('k_sy', 'syf')):
    k = K[key].fillna('').to_numpy(object)
    ev = pd.DataFrame({'key': k[fac & np.isfinite(vis)], 't': vis[fac & np.isfinite(vis)]})
    ev = ev[ev.key != ''].sort_values(['key', 't']).reset_index(drop=True)
    ev['c'] = ev.groupby('key').cumcount() + 1; ev['te'] = ev.t
    q = pd.DataFrame({'key': k, 'td': td, 'mid': np.arange(n)})
    q = q[q.key != '']
    res = {}
    for lag, nm_ in ((0, 'a'), (3600, 'b')):
        qq = q.assign(tq=q.td - lag - 1e-6).sort_values('tq')
        m = pd.merge_asof(qq, ev.rename(columns={'t': 'tq'}).sort_values('tq'), on='tq', by='key', direction='backward', allow_exact_matches=False)
        res[nm_] = m.set_index('mid')
    a = res['a'].reindex(np.arange(n)); b = res['b'].reindex(np.arange(n))
    cnt = a.c.fillna(0).to_numpy() - b.c.fillna(0).to_numpy()
    since = (td - a.te.to_numpy()) / 60.0
    since[since > 360] = np.nan
    Out[f'{p}_n60'] = np.where(k != '', cnt, np.nan); Out[f'{p}_since'] = since
log('name/symbol factory memory done')
# ---------------- slot 0-1 trades
TR = pd.concat([d for d in (pd.read_parquet(f, columns=['mid', 'rel', 'sig', 'ei', 'is_buy', 'sol', 'user', 'outer']) for f in sorted(glob.glob(f'{F}/x/tr_*.parquet'))) if len(d)],
               ignore_index=True)
TR['mid'] = TR.mid.astype(np.int64); TR = TR.drop_duplicates(['sig', 'ei'])
TR = TR[TR.mid < n]
TR['cr'] = crm[TR.mid.to_numpy()]
B = TR[(TR.is_buy == 1) & (TR.user != TR.cr)].reset_index(drop=True)
del TR
log(f'buys rel<=1 (non-creator) {len(B)}')
nw = B.groupby(['mid', 'sig']).user.nunique().rename('ntxw').reset_index()
B = B.merge(nw, on=['mid', 'sig'], how='left')
M = B[B.ntxw >= 2]
g = B.groupby('mid'); gm = M.groupby('mid')
nb = g.user.nunique(); sb = g.sol.sum()
Out['mb_wallets'] = gm.user.nunique().reindex(np.arange(n)).fillna(0).to_numpy()
Out['mb_ntx'] = gm.sig.nunique().reindex(np.arange(n)).fillna(0).to_numpy()
Out['mb_wallet_share'] = (gm.user.nunique() / nb).reindex(np.arange(n)).to_numpy()
Out['mb_sol_share'] = (gm.sol.sum() / sb.clip(lower=1e-12)).reindex(np.arange(n)).to_numpy()
Out.loc[nb.reindex(np.arange(n)).isna().to_numpy(), ['mb_wallet_share', 'mb_sol_share']] = np.nan
Out.loc[(nb.reindex(np.arange(n)).fillna(0) > 0).to_numpy() & Out.mb_wallet_share.isna().to_numpy(), ['mb_wallet_share', 'mb_sol_share']] = 0.0
# outer program of multi-wallet txs
top = M.groupby('mid').outer.agg(lambda s: s.fillna('?').value_counts().index[0])
progs = top.value_counts(); pid = {p: i for i, p in enumerate(progs.index)}
mo = top.map(pid).reindex(np.arange(n)).to_numpy()  # NaN = no multi tx
Out['mb_outer_id'] = mo
log(f'multi-wallet outer programs: {len(progs)}; top {progs.head(5).to_dict()}')
# factory share of earlier launches with the same multi-buy program (results visible in last 6 h)
mf = np.full(n, np.nan); mn = np.zeros(n)
for p_, i in pid.items():
    idx = np.nonzero(mo == i)[0]
    if len(idx) < 20: continue
    v = vis[idx]; ok = np.isfinite(v); o = np.argsort(v[ok]); vs = v[ok][o]; fs = np.concatenate([[0], np.cumsum(fac[idx][ok][o])])
    h = np.searchsorted(vs, td[idx], 'left'); l = np.searchsorted(vs, td[idx] - 21600, 'left'); c = h - l
    mn[idx] = c; mf[idx] = np.where(c >= 20, (fs[h] - fs[l]) / np.maximum(c, 1), np.nan)
Out['mb_outer_fac6h'] = mf; Out['mb_outer_n6h'] = mn
# production (learner/fac_daily.py): the program -> id map and each program's launch count, for aiden-live's facmodel.rs
json.dump({str(p_): [int(i), int((mo == i).sum())] for p_, i in pid.items()}, open(f'{F}/feats2_programs.json.tmp', 'w'))
import os as _os; _os.replace(f'{F}/feats2_programs.json.tmp', f'{F}/feats2_programs.json')
log('multi-buy features done')
# ---------------- wallet histories (factory / other rug), causal, like traces.py wallet_hist
W01 = B.drop_duplicates(['mid', 'user'])[['mid', 'user']]
uid, uniq = pd.factorize(W01.user); W01 = W01.assign(u=uid.astype(np.int64))
wl = W01.groupby('mid').u.apply(np.array).to_dict()
log(f'wallet lists {len(wl)} launches, {len(uniq)} wallets')
order = np.argsort(ts, kind='stable')
nprev = collections.Counter(); nvis = collections.Counter(); nf = collections.Counter(); no_ = collections.Counter()
o_known = np.full(n, np.nan); o_fr = np.full(n, np.nan); o_with = np.full(n, np.nan); o_fsh = np.full(n, np.nan); o_osh = np.full(n, np.nan)
pend = []; addq = []; i = 0
while i < n:
    j = i; tc = ts[order[i]]
    while j < n and ts[order[j]] == tc: j += 1
    for k in addq:
        for u in wl.get(k, ()):
            nprev[u] += 1
            if np.isfinite(vis[k]): heapq.heappush(pend, (vis[k], k, u))
    addq = []
    while pend and pend[0][0] < tc + 1:
        v, k, u = heapq.heappop(pend); nvis[u] += 1
        if fac[k]: nf[u] += 1
        elif orug[k]: no_[u] += 1
    for q in range(i, j):
        k = order[q]; us = wl.get(k)
        if us is not None and len(us):
            o_known[k] = sum(1 for u in us if nprev[u] > 0)
            nv = sum(nvis[u] for u in us); fr = sum(nf[u] for u in us); orr = sum(no_[u] for u in us)
            o_fr[k] = fr; o_with[k] = sum(1 for u in us if nf[u] > 0)
            if nv: o_fsh[k] = fr / nv; o_osh[k] = orr / nv
        addq.append(k)
    i = j
Out['fw_known'] = o_known; Out['fw_frugs'] = o_fr; Out['fw_with_frug'] = o_with; Out['fw_frugshare'] = o_fsh; Out['fw_orugshare'] = o_osh
log('wallet factory history done')
# ---------------- wallet pair co-occurrence
mids = []; pa = []
first40 = W01.groupby('mid').head(40)
for k, us in first40.groupby('mid').u:
    a = np.sort(us.to_numpy())
    if len(a) < 2: continue
    ii, jj = np.triu_indices(len(a), 1)
    pa.append(a[ii] * (1 << 32) + a[jj]); mids.append(np.full(len(ii), k, np.int32))
pa = np.concatenate(pa); mids = np.concatenate(mids)
log(f'pair events {len(pa)}')
tp = ts[mids]
o = np.lexsort((tp, pa)); pa = pa[o]; mids = mids[o]; tp = tp[o]
newg = np.r_[True, pa[1:] != pa[:-1]]; gstart = np.maximum.accumulate(np.where(newg, np.arange(len(pa)), 0))
newt = newg | np.r_[True, tp[1:] != tp[:-1]]; tstart = np.maximum.accumulate(np.where(newt, np.arange(len(pa)), 0))
prior = tstart - gstart  # earlier events of the same pair with ts strictly smaller
# factory co-occurrence visible before td: reveal events (pair, vis) for factory launches, queries (pair, td)
isf = fac[mids] & np.isfinite(vis[mids])
rp = pa[isf]; rt = vis[mids[isf]]
qp = pa; qt = tp + 1
allp = np.concatenate([qp, rp]); allt = np.concatenate([qt, rt]); kind = np.concatenate([np.zeros(len(qp), np.int8), np.ones(len(rp), np.int8)])
qidx = np.concatenate([np.arange(len(qp)), np.full(len(rp), -1)])
o2 = np.lexsort((kind, allt, allp))  # at equal time the query comes first (strict vis < td)
allp = allp[o2]; kind = kind[o2]; qidx = qidx[o2]
cs = np.cumsum(kind)
ng = np.r_[True, allp[1:] != allp[:-1]]
base = np.maximum.accumulate(np.where(ng, np.arange(len(allp)), 0))
cs0 = np.where(base > 0, cs[base - 1], 0)
fcount = np.zeros(len(qp), np.int64); qm = kind == 0
fcount[qidx[qm]] = (cs - cs0)[qm]
del allp, allt, kind, qidx, cs, base, cs0, o2
log('pair counts done')
P = pd.DataFrame({'mid': mids, 'prior': prior, 'fpr': fcount, 'a': pa >> 32, 'b': pa & ((1 << 32) - 1)})
gp = P.groupby('mid')
npairs = gp.size()
Out['pr_npairs'] = npairs.reindex(np.arange(n)).to_numpy()
Out['pr_seen'] = gp.prior.apply(lambda s: (s > 0).sum()).reindex(np.arange(n)).to_numpy() if False else (P.prior > 0).groupby(P.mid).sum().reindex(np.arange(n)).to_numpy()
Out['pr_seen_share'] = Out.pr_seen / Out.pr_npairs
Out['pr_max'] = gp.prior.max().reindex(np.arange(n)).to_numpy()
Out['pr_fac'] = (P.fpr > 0).groupby(P.mid).sum().reindex(np.arange(n)).to_numpy()
Out['pr_fac_share'] = Out.pr_fac / Out.pr_npairs
Out['pr_fac_max'] = gp.fpr.max().reindex(np.arange(n)).to_numpy()
# wallets in a seen pair / in a factory pair
S1 = P[P.prior > 0]; S2 = P[P.fpr > 0]
nw40 = first40.groupby('mid').size()
for nm_, Sx in (('pr_wal_share', S1), ('pr_fac_wal_share', S2)):
    w = pd.concat([Sx[['mid', 'a']].rename(columns={'a': 'u'}), Sx[['mid', 'b']].rename(columns={'b': 'u'})]).drop_duplicates()
    Out[nm_] = (w.groupby('mid').size() / nw40).reindex(np.arange(n)).to_numpy()
    Out.loc[Out[nm_].isna() & Out.pr_npairs.notna(), nm_] = 0.0
del P, S1, S2
log('pair features done')
# ---------------- payer == creator
CX = pd.concat([pd.read_parquet(f, columns=['mint', 'payer']) for f in sorted(glob.glob(f'{F}/x/cx_*.parquet'))]).drop_duplicates('mint')
pm = Lb[['mint']].merge(CX, on='mint', how='left').payer.to_numpy(object)
Out['x_payer_is_creator'] = np.where(pd.isna(pm), np.nan, (pm == crm).astype(float))
Out.to_parquet(f'{F}/feats2.parquet')
log(f'wrote feats2 {Out.shape}')
print(Out.drop(columns=['mint']).describe().T.round(3).to_string())
