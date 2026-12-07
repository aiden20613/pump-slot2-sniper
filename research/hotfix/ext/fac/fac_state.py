"""aiden-live's long histories for the factory detector (facmodel.rs), as of UNTIL (= the start of the trading day), from the
same tables the research's feats2.py / traces.py read (cache labels.parquet, x/tr_*.parquet, launch tables):

  wallets  every slot 0-1 non-creator buyer wallet (W01 of feats2/traces): launches it bought with ts < UNTIL (nprev), and of
           those with a result visible before UNTIL (vis < UNTIL): results (nvis), rugs (nrug), factory rugs (nf)
  pairs    every wallet pair among a launch's first 40 W01 wallets: launches with ts < UNTIL (prior), factory launches with
           vis < UNTIL (fac)
  tail     launches with ts < UNTIL whose result shows at or after UNTIL (vis >= UNTIL): ts, vis, rug, fac, W01 wallets
           (aiden-live reveals them itself)

    python fac_state.py --cache DIR --until TS --out FILE

FILE (little endian): b'FACST001', until i64, nw u64, np u64, nt u64,
  wallet keys u64[nw] (sorted), counts u32[nw][4] (nprev, nvis, nrug, nf),
  pair keys u64[np] (sorted), counts u32[np][2] (prior, fac),
  nt x (ts i64, vis f64, rug u8, fac u8, n u32, wallet keys u64[n]).
wallet key = first 8 bytes of the pubkey, little endian (rugmodel.rs wkey); pair key = pkey(min, max) below (facmodel.rs).
"""
import argparse, glob, struct, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "/root/aiden-bot/research/hotfix/ext/fac"); from facenv import LFILES  # noqa: E402

ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'; IDX = {c: i for i, c in enumerate(ALPH)}
M64 = (1 << 64) - 1
t0 = time.time()


def log(m):
    import resource
    pk = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
    print(f'[{time.time()-t0:6.0f}s] {m} [peak RSS {pk:.2f} GB]', flush=True)


def wkey(s):
    n = 0
    for c in s.encode(): n = n * 58 + IDX[c]
    return int.from_bytes(n.to_bytes(32, 'big')[:8], 'little')


def mix(x):
    x = np.asarray(x, np.uint64)
    with np.errstate(over='ignore'):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        return x ^ (x >> np.uint64(31))


def pkey(a, b):
    """unordered pair key of two wallet keys (a <= b)."""
    with np.errstate(over='ignore'):
        return mix(np.asarray(a, np.uint64) ^ mix(np.asarray(b, np.uint64) + np.uint64(0x9e3779b97f4a7c15)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True); ap.add_argument('--until', type=int, required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); F = a.cache; U = float(a.until)
    Lb = pd.read_parquet(f'{F}/labels.parquet', columns=['mid', 'mint', 'ts', 'rug', 'fac', 'vis'])
    assert (Lb.mid.to_numpy() == np.arange(len(Lb))).all()
    n = len(Lb); ts = Lb.ts.to_numpy(np.int64).astype(float); vis = Lb.vis.to_numpy(float)
    fac = (Lb.fac.to_numpy() == 1); rug = Lb.rug.to_numpy(bool) & np.isfinite(vis)
    cre = pd.concat([pd.read_parquet(f, columns=['mint', 'creator']) for f in LFILES]).drop_duplicates('mint')
    crm = Lb[['mint']].merge(cre, on='mint', how='left').creator.to_numpy(object)
    # feats2.py: slot 0-1 trades -> non-creator buys B (file order) -> W01
    TR = pd.concat([d for d in (pd.read_parquet(f, columns=['mid', 'rel', 'sig', 'ei', 'is_buy', 'sol', 'user', 'outer']) for f in sorted(glob.glob(f'{F}/x/tr_*.parquet'))) if len(d)],
                   ignore_index=True)
    TR['mid'] = TR.mid.astype(np.int64); TR = TR.drop_duplicates(['sig', 'ei'])
    TR = TR[TR.mid < n]
    TR['cr'] = crm[TR.mid.to_numpy()]
    B = TR[(TR.is_buy == 1) & (TR.user != TR.cr)].reset_index(drop=True)
    del TR
    W01 = B.drop_duplicates(['mid', 'user'])[['mid', 'user']].reset_index(drop=True)
    del B
    uid, uniq = pd.factorize(W01.user)
    keys = np.array([wkey(u) for u in uniq], dtype=np.uint64)
    assert len(np.unique(keys)) == len(keys), 'wallet key collision'
    mid = W01.mid.to_numpy(np.int64); wk = keys[uid]
    log(f'W01 rows {len(W01)}, wallets {len(keys)}')
    # wallets
    pre = ts[mid] < U
    rv = np.isfinite(vis[mid]) & (vis[mid] < U)
    cnt = np.zeros((len(keys), 4), np.uint32)
    cnt[:, 0] = np.bincount(uid[pre], minlength=len(keys))
    cnt[:, 1] = np.bincount(uid[rv], minlength=len(keys))
    cnt[:, 2] = np.bincount(uid[rv & rug[mid]], minlength=len(keys))
    cnt[:, 3] = np.bincount(uid[rv & fac[mid]], minlength=len(keys))
    keep = cnt[:, 0] > 0
    o = np.argsort(keys[keep]); wkeys = keys[keep][o]; wcnt = cnt[keep][o]
    # pairs: first 40 W01 wallets of each launch
    f40 = W01.assign(k=wk).groupby('mid').head(40)
    pa = []; pm = []
    for k, g in f40.groupby('mid').k:
        x = np.sort(g.to_numpy())
        if len(x) < 2: continue
        ii, jj = np.triu_indices(len(x), 1)
        pa.append(pkey(x[ii], x[jj])); pm.append(np.full(len(ii), k, np.int64))
    pa = np.concatenate(pa); pm = np.concatenate(pm)
    log(f'pair events {len(pa)}')
    m1 = ts[pm] < U; m2 = fac[pm] & np.isfinite(vis[pm]) & (vis[pm] < U)
    sel = m1
    u, inv = np.unique(pa[sel], return_inverse=True)
    prior = np.bincount(inv, minlength=len(u)).astype(np.uint32)
    facc = np.zeros(len(u), np.uint32)
    pf = pa[m2]; pos = np.searchsorted(u, pf); assert (u[pos] == pf).all()
    np.add.at(facc, pos, 1)
    log(f'pairs {len(u)} (prior max {prior.max()}, with a factory launch {int((facc > 0).sum())})')
    # tail
    tail = np.nonzero((ts < U) & np.isfinite(vis) & (vis >= U))[0]
    wl = W01.assign(k=wk).groupby('mid').k.apply(np.array).to_dict()
    with open(a.out, 'wb') as f:
        f.write(b'FACST001'); f.write(struct.pack('<qQQQ', int(U), len(wkeys), len(u), len(tail)))
        f.write(wkeys.astype('<u8').tobytes()); f.write(wcnt.astype('<u4').tobytes())
        f.write(u.astype('<u8').tobytes()); f.write(np.stack([prior, facc], 1).astype('<u4').tobytes())
        for k in tail:
            w = wl.get(k, np.zeros(0, np.uint64))
            f.write(struct.pack('<qdBBI', int(ts[k]), float(vis[k]), int(rug[k]), int(fac[k]), len(w))); f.write(np.asarray(w, '<u8').tobytes())
    log(f'wrote {a.out}: until {int(U)}, wallets {len(wkeys)}, pairs {len(u)}, tail launches {len(tail)}')


if __name__ == '__main__':
    main()
