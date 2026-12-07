"""PARITY setup: a SOL-ONLY universe from OUR extraction (cache_sol/, launches_sol/), so our pipeline's family inputs on SOL rows can be
compared with the SOL research's stored values (traps XL = learner build; pipeline-fac feats2; traps pit/wfeat; rwfix rwx).
stage prep: subset + remap mids; stage cmp DAY: run after labels/feats2/build_new on cache_sol -> parity_inputs.txt"""
import os, sys, glob, json, numpy as np, pandas as pd
NM = '/root/aiden-bot/research/nonsol-newmodels'; C = f'{NM}/cache'; CS = f'{NM}/cache_sol'
def prep():
    for d in ('x', 'rt'): os.makedirs(f'{CS}/{d}', exist_ok=True)
    os.makedirs(f'{NM}/launches_sol', exist_ok=True)
    T = pd.read_parquet(f'{C}/targets.parquet')
    S = T[~T.nonsol & (T.day <= '2026-11-20')].reset_index(drop=True); newmid = pd.Series(np.arange(len(S), dtype=np.int32), index=S.mid.to_numpy())
    S['mid'] = np.arange(len(S), dtype=np.int32); S.to_parquet(f'{CS}/targets.parquet', index=False)
    for f in glob.glob(f'{NM}/launches/*.parquet'):
        d = pd.read_parquet(f); d = d[d.day <= '2026-11-20']; d[~d.nonsol].to_parquet(f'{NM}/launches_sol/' + os.path.basename(f), index=False)
    F = pd.read_parquet(f'{C}/feats.parquet'); F[F.mint.isin(set(S.mint))].to_parquet(f'{CS}/feats.parquet', index=False)
    for kind, pat in (('x', 'x/tr_*.parquet'), ('rt', 'rt/*.parquet')):
        for f in glob.glob(f'{C}/{pat}'):
            d = pd.read_parquet(f); d = d[d.mid.isin(newmid.index)].copy(); d['mid'] = d.mid.map(newmid).astype(np.int64)
            d.to_parquet(f.replace(C, CS))
    for f in glob.glob(f'{C}/x/cx_*.parquet'):
        os.link(f, f.replace(C, CS)) if not os.path.exists(f.replace(C, CS)) else None
    print('SOL universe', len(S))
def cmp(day):
    sys.path.insert(0, '/root/aiden-bot/learner'); import f1fix_daily as L
    T = '/root/aiden-bot/research/traps/cache'
    fs = json.load(open(f'{T}/cols_l.json')); ML = pd.read_parquet(f'{T}/ML.parquet', columns=['mint', 'day'])
    i = np.nonzero(ML.day.to_numpy() == day)[0]; XL = np.load(f'{T}/XL.npy', mmap_mode='r'); A = pd.DataFrame(np.asarray(XL[i]), columns=fs, index=ML.mint.to_numpy()[i])
    NF = pd.read_parquet(f'{CS}/newf.parquet').set_index('mint'); F2 = pd.read_parquet(f'{CS}/feats2.parquet').drop(columns='mid').drop_duplicates('mint').set_index('mint')
    B = pd.concat([NF[L.NEW], F2[L.F2]], axis=1).reindex(A.index)
    out = [f'PARITY of the 49 new family inputs (18 bait NEW + 31 factory-index F2) on SOL rows of {day}: our pipeline in SOL-only mode vs the',
           f'SOL research matrix (traps/cache/XL.npy = learner f1fix build); rows {len(A)}']
    eq = {}
    for c in L.NEW + L.F2:
        a = A[c].to_numpy(float); b = B[c].to_numpy(float)
        eq[c] = np.mean(np.isclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True))
    E = pd.Series(eq); out.append(f'cells equal {E.mean():.5f}; rows all 49 equal {np.mean(np.all([np.isclose(A[c].to_numpy(float), B[c].to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True) for c in E.index], axis=0)):.5f}')
    out.append('columns < 100%: ' + ', '.join(f'{c} {v:.4f}' for c, v in E[E < 1].sort_values().items()))
    # same inputs in the SHARED (SOL + non-SOL) universe: how much does shared history move SOL rows?
    XA = np.load(f'{C}/X146.npy', mmap_mode='r'); MA = pd.read_parquet(f'{C}/MA.parquet', columns=['mint', 'day'])
    j = np.nonzero(MA.day.to_numpy() == day)[0]; Bs = pd.DataFrame(np.asarray(XA[j]), columns=fs, index=MA.mint.to_numpy()[j]).reindex(A.index)
    e2 = pd.Series({c: np.mean(np.isclose(A[c].to_numpy(float), Bs[c].to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True)) for c in fs})
    out.append(f'(info) SHARED universe vs SOL research, all 146 inputs on SOL rows of {day}: cells equal {e2.mean():.4f}; lowest: ' +
               ', '.join(f'{c} {v:.3f}' for c, v in e2.sort_values().head(12).items()))
    txt = '\n'.join(out); print(txt); open(f'{NM}/parity_inputs.txt', 'a').write(txt + '\n')
if __name__ == '__main__':
    prep() if sys.argv[1] == 'prep' else cmp(sys.argv[2])
