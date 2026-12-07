"""link_f1fac COPY of research/fplink/link.py + FACTORY extras (labels.parquet fac revealed at vis = rug ts+2+secs / else ts+150):
  lkx_gfac_n   creator group's earlier launches revealed as factory rugs (count)
  lkx_gfac_sh  ... share of the group's revealed launches
  lkx_bfac_max max factory count over slot 0-1 buyers' other groups
  lkx_cfac     creator wallet's own earlier launches revealed factory (count; reuse of a factory creator)
Original doc: fplink point-in-time wallet-link inputs, built ONLY from pump-feed relay extracts (x/*.npz from xl.py) + launch table
times/outcomes. One causal pass in slot order over all launches 9 Oct .. 6 Dec:
  edges   : create-tx co-signers (+ the launch's creator) and multi-user pump txs -> union-find (skipped if an end is a hub)
  hub     : wallet with > N participations (creator / slot 0-1 trade / create-tx signer / multi-user tx) in the previous UTC
            day or so far today -> no unions through it, ignored as participant
  decision: at the end of slot create+1 (= before the slot-2 buy) -> inputs from the creator's group (+ slot 0-1 buyers' groups)
  reveal  : ret/rug of a launch only after ts+2+secs (+1 slot); whale-hit (>= 15 SOL non-creator buy within 180 s) after ts+180
  whales  : a wallet is a known whale from its first >= 15 SOL buy on (any mint) onwards
Signers are wallets (program accounts never sign), so the program-account filter is structural.
usage: python link.py N [OUTTAG]  -> cache/link_<N>.parquet (lid = launch-table row index, inputs lk_*)"""
import glob, sys, time, bisect
import numpy as np, pandas as pd
S = '/root/aiden-bot/research/fplink'; OUTD = '/root/aiden-bot/research/link_f1fac/cache'
N = float(sys.argv[1]); TAG = sys.argv[2] if len(sys.argv) > 2 else str(sys.argv[1])
t0 = time.time()
def log(m): print(f'[{time.time()-t0:6.0f}s] {m}', flush=True)
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
def wid58(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return int.from_bytes(n.to_bytes(32, 'big')[:8], 'little', signed=True)

L = pd.read_parquet(f'{S}/cache/L.parquet')
nL = len(L)
ct, s0i, s0s, wi, ws, mu = [], [], [], [], [], []
for f in sorted(f for f in glob.glob(f'{S}/x/*.npz') if '.tmp' not in f):
    z = np.load(f)
    ct.append(z['ct']); s0i.append(z['s0i']); s0s.append(z['s0s']); wi.append(z['wi']); ws.append(z['ws']); mu.append(z['mu'])
CT = np.vstack(ct); S0 = np.vstack(s0i); S0s = np.concatenate(s0s); WI = np.vstack(wi); WS = np.concatenate(ws); MU = np.vstack(mu)
CT = np.unique(CT, axis=0)
log(f'loaded CT {len(CT)} S0 {len(S0)} W {len(WI)} MU {len(MU)}')
CW = np.load(f'{S}/cache/creator_wid.npy'); assert len(CW) == nL
LB = pd.read_parquet('/root/.hermes/cache/scratch/link_f1fac/fac/labels.parquet', columns=['mint', 'fac', 'vis']).drop_duplicates('mint').set_index('mint')
FACL = LB.fac.reindex(L.mint).to_numpy(np.float64); VIS = LB.vis.reindex(L.mint).to_numpy(np.float64)
# wallet index
allw = np.concatenate([CT[:, 2], S0[:, 2], WI[:, 2], MU[:, 1], MU[:, 2], CW])
uw, inv = np.unique(allw, return_inverse=True); nW = len(uw)
o = 0
def take(n):
    global o
    r = inv[o:o + n]; o += n; return r
ct_w = take(len(CT)); s0_w = take(len(S0)); w_w = take(len(WI)); mu_a = take(len(MU)); mu_b = take(len(MU)); cw = take(nL)
log(f'wallets {nW}')
# time <-> slot
slot = L.slot.to_numpy(np.int64); ts = L.ts.to_numpy(np.float64)
okt = np.isfinite(ts) & (slot > 0)
srt = np.argsort(slot[okt]); SL = slot[okt][srt].astype(np.float64); TS = np.maximum.accumulate(ts[okt][srt])
def t2s(t): return np.ceil(np.interp(t, TS, SL)).astype(np.int64)
def s2day(s): return pd.to_datetime(np.interp(s, SL, TS), unit='s').strftime('%Y-%m-%d').to_numpy()
ret = L.ret.to_numpy(np.float64); secs = L.secs.fillna(120).to_numpy(np.float64)
use = L['first'].to_numpy() & okt  # first copy of each mint, has a slot
# whale hit (label, revealed at ts+180): any >= 15 SOL buy by a non-creator within 180 s
wmid = WI[:, 0]; wslot = WI[:, 1]
whit = np.zeros(nL, bool)
m = wmid >= 0
cand = np.nonzero(m)[0]
lim = t2s(ts[wmid[cand]] + 180)
hit = (w_w[cand] != cw[wmid[cand]]) & (wslot[cand] <= lim)
whit[wmid[cand][hit]] = True
# events: (slot, prio, kind, a, b)   kinds: 0 edge, 1 whale, 2 decision, 3 reveal-ret, 4 reveal-whale
ev = []
# create-tx signers: star from creator of that launch + all signers
ev.append(np.stack([CT[:, 1], np.zeros(len(CT), np.int64), np.zeros(len(CT), np.int64), cw[CT[:, 0]], ct_w], 1))
ev.append(np.stack([MU[:, 0], np.zeros(len(MU), np.int64), np.zeros(len(MU), np.int64), mu_a, mu_b], 1))
ev.append(np.stack([wslot, np.ones(len(WI), np.int64), np.ones(len(WI), np.int64), w_w, np.zeros(len(WI), np.int64)], 1))
li = np.nonzero(use)[0]
ev.append(np.stack([slot[li] + 1, np.full(len(li), 2), np.full(len(li), 2), li, np.zeros(len(li), np.int64)], 1))
rv = li[np.isfinite(ret[li])]
ev.append(np.stack([t2s(ts[rv] + 2 + secs[rv]) + 1, np.zeros(len(rv), np.int64) - 1, np.full(len(rv), 3), rv, np.zeros(len(rv), np.int64)], 1))
ev.append(np.stack([t2s(ts[li] + 180) + 1, np.zeros(len(li), np.int64) - 1, np.full(len(li), 4), li, np.zeros(len(li), np.int64)], 1))
fv = li[np.isfinite(VIS[li]) & np.isfinite(FACL[li])]
ev.append(np.stack([t2s(VIS[fv]) + 1, np.zeros(len(fv), np.int64) - 1, np.full(len(fv), 5), fv, np.zeros(len(fv), np.int64)], 1))
E = np.vstack(ev); E = E[np.lexsort((E[:, 1], E[:, 0]))]
log(f'events {len(E)}')
# slot 0-1 buyers per launch
s0o = np.lexsort((S0[:, 1], S0[:, 0])); S0m = S0[s0o, 0]; S0w = s0_w[s0o]; S0b = S0[s0o, 3]; S0sol = S0s[s0o]
st = np.searchsorted(S0m, np.arange(nL)); en = np.searchsorted(S0m, np.arange(nL), side='right')
# day boundaries (slot of each UTC midnight)
days = sorted(set(L.day))
dstart = {d: int(np.interp(pd.Timestamp(d).timestamp(), TS, SL)) for d in days}
bounds = sorted(dstart.values())
parent = list(range(nW)); size = [1] * nW; nwh = [0] * nW
iswh = np.zeros(nW, bool); app = np.zeros(nW, np.int32)
cnt_prev = np.zeros(nW, np.int32); cnt_today = np.zeros(nW, np.int32)
G = {}  # root -> [n_launch, times(list), n_rev, n_rug, sum_ret, n_wrev, n_whit]
def find(x):
    r = x
    while parent[r] != r: r = parent[r]
    while parent[x] != r: parent[x], x = r, parent[x]
    return r
def hub(w): return cnt_prev[w] > N or cnt_today[w] > N
def union(a, b):
    ra, rb = find(a), find(b)
    if ra == rb: return
    if size[ra] < size[rb]: ra, rb = rb, ra
    parent[rb] = ra; size[ra] += size[rb]; nwh[ra] += nwh[rb]
    gb = G.pop(rb, None)
    if gb is not None:
        ga = G.get(ra)
        if ga is None: G[ra] = gb
        else:
            ga[0] += gb[0]; ga[1] = sorted(ga[1] + gb[1]); ga[2] += gb[2]; ga[3] += gb[3]; ga[4] += gb[4]; ga[5] += gb[5]; ga[6] += gb[6]; ga[7] += gb[7]; ga[8] += gb[8]
NF = ['lk_in_group', 'lk_gsize', 'lk_n1h', 'lk_n6h', 'lk_n24h', 'lk_ntot', 'lk_nrev', 'lk_rug', 'lk_ret', 'lk_whit',
      'lk_gwhale', 'lk_cfresh', 'lk_capp', 'lk_bapp_max', 'lk_bapp_n', 'lk_b_glaunch', 'lk_b_gwhale', 'lk_b_whale', 'lk_chub', 'lkx_gfac_n', 'lkx_gfac_sh', 'lkx_bfac_max', 'lkx_cfac']
F = np.full((nL, len(NF)), np.nan, np.float32)
credit = np.full(nL, -1, np.int64); cfac = np.zeros(nW, np.int32)
bi = 0
for s, _, k, a, b in E.tolist():
    while bi < len(bounds) and s >= bounds[bi]:
        cnt_prev = cnt_today; cnt_today = np.zeros(nW, np.int32); bi += 1
    if k == 0:
        cnt_today[a] += 1; cnt_today[b] += 1
        if a != b and not hub(a) and not hub(b): union(a, b)
    elif k == 1:
        if not iswh[a]:
            iswh[a] = True; nwh[find(a)] += 1
    elif k == 2:
        i = a; c = cw[i]; tnow = ts[i]
        bs = set(int(x) for x, isb in zip(S0w[st[i]:en[i]], S0b[st[i]:en[i]]) if isb and x != c)
        ch = hub(c)
        f = F[i]
        f[18] = 1.0 if ch else 0.0
        f[22] = cfac[c]
        f[11] = 1.0 if app[c] == 0 else 0.0; f[12] = app[c]
        best_ntot = 0
        if not ch:
            rc = find(c); g = G.get(rc)
            f[1] = size[rc]; f[10] = nwh[rc]
            if g is not None:
                tl = g[1]
                cut = bisect.bisect_left(tl, tnow - 86400)
                if cut: del tl[:cut]
                n = len(tl)
                f[2] = n - bisect.bisect_left(tl, tnow - 3600); f[3] = n - bisect.bisect_left(tl, tnow - 21600); f[4] = n
                f[5] = g[0]; f[6] = g[2]
                if g[2]: f[7] = g[3] / g[2]; f[8] = g[4] / g[2]
                if g[5]: f[9] = g[6] / g[5]
                best_ntot = g[0]
                f[19] = g[8]
                if g[7]: f[20] = g[8] / g[7]
            else:
                f[2] = f[3] = f[4] = f[5] = f[6] = 0; f[19] = 0
        else:
            rc = -1
        bmax = 0; bn = 0; bgl = 0; bgw = 0; bw = 0; bfac = 0
        for w in bs:
            if hub(w): continue
            ap = app[w]; bmax = max(bmax, ap); bn += ap > 0; bw = max(bw, int(iswh[w]))
            rb = find(w)
            if rb != rc:
                gb = G.get(rb)
                if gb is not None: bgl = max(bgl, gb[0]); bfac = max(bfac, gb[8])
                bgw = max(bgw, nwh[rb])
        f[21] = bfac
        f[13] = bmax; f[14] = bn; f[15] = bgl; f[16] = bgw; f[17] = bw
        f[0] = 1.0 if max(best_ntot, bgl) >= 2 else 0.0
        # update
        app[c] += 1; cnt_today[c] += 1
        for w in bs:
            app[w] += 1; cnt_today[w] += 1
        if not ch:
            rc = find(c); g = G.get(rc)
            if g is None: G[rc] = [1, [tnow], 0, 0, 0.0, 0, 0, 0, 0]
            else: g[0] += 1; bisect.insort(g[1], tnow)
            credit[i] = c
    elif k == 3:
        if credit[a] >= 0:
            g = G.get(find(credit[a]))
            if g is not None:
                g[2] += 1; g[3] += ret[a] < -0.4; g[4] += max(-1.0, min(1.0, ret[a]))
    elif k == 4:
        if credit[a] >= 0:
            g = G.get(find(credit[a]))
            if g is not None:
                g[5] += 1; g[6] += int(whit[a])
    else:
        if FACL[a] > 0: cfac[cw[a]] += 1
        if credit[a] >= 0:
            g = G.get(find(credit[a]))
            if g is not None:
                g[7] += 1; g[8] += int(FACL[a] > 0)
log(f'pass done; groups {len(G)}, hubs-ish today {(cnt_today > N).sum()}')
out = pd.DataFrame(F, columns=NF); out.insert(0, 'lid', np.arange(nL)); out['whit_label'] = whit
out = out[use].reset_index(drop=True)
out.to_parquet(f'{OUTD}/link_{TAG}.parquet')
K = L[use].reset_index(drop=True)
desc = out.assign(day=K.day.values).groupby('day')[['lk_in_group', 'lk_cfresh', 'lkx_gfac_n', 'lkx_gfac_sh', 'lkx_bfac_max', 'lkx_cfac']].mean().tail(5)
log(f'wrote link_{TAG}: {out.shape}\n{desc}\nin_group overall {out.lk_in_group.mean():.3f}')
