"""Live parity: target-f1fix f1-replay --f1fix-dir rows (every decision) vs the research matrix (research/f1fix cache/X.npy) and scores.
  python cmp_replay.py REPLAY.jsonl DAY MODELDIR [OUT.txt]
(1) all 146 inputs per launch (81 fp + 16 fast + 18 new + 31 factory) equal?  (2) replay score == the same model (MODELDIR, python
lightgbm) on the research inputs?  (3) picks: replay vs that model on research inputs, and vs research V1F seed-1 (its own model)."""
import json, sys
import numpy as np, pandas as pd, lightgbm as lgb
F, D, MD = sys.argv[1:4]
R = '/root/aiden-bot/research/f1fix/cache'
C = json.load(open(f'{R}/cols.json')); fs = C['FP'] + C['FAST'] + C['NEW'] + C['F2']
FI = json.load(open('/root/aiden-bot/models-live/fac.json'))['features'][97:97 + 61]  # facmodel FI order (fac.json lists F1's 97 first)
eng = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
rows = {}
FEAT_NAMES = None
for l in open(F):
    d = json.loads(l)
    x = d.get('f1fix')
    if not x or d['mint'] in rows: continue
    rows[d['mint']] = d
# engine FEATURES order = d['feats'] order: take names from the binary's fp feature list via models/meta.json? use aiden-live FEATURES dump
import subprocess
src = open('/root/aiden-bot/src/engine.rs').read()
i = src.index('pub const FEATURES: [&str; NF] = ['); j = src.index('];', i)
FEATURES = [t.strip().strip('"') for t in src[i:j].split('= [', 1)[1].replace('\n', ' ').split(',') if t.strip()]
NEW = C['NEW']
def vec(d):
    f = dict(zip(FEATURES, d['feats'])); f.update(zip(C['FAST'], d['fast'])); f.update(zip(NEW, d['f1fix']['new']))
    f.update(zip(FI, d['f1fix']['fac']))
    return [np.nan if f[c] is None else f[c] for c in fs]
M = pd.read_parquet(f'{R}/meta.parquet', columns=['mint', 'day', 'ts'])
X = np.load(f'{R}/X.npy', mmap_mode='r')
ix = np.nonzero(M.day.to_numpy() == D)[0]
mints = M.mint.to_numpy()[ix]
have = np.array([m in rows for m in mints])
ix2 = ix[have]; mi = mints[have]
Rx = np.asarray(X[ix2]); Lx = np.array([vec(rows[m]) for m in mi], dtype=float)
eq = (Rx == Lx) | (np.isnan(Rx) & np.isnan(Lx))
out = [f'{D}: research rows {len(ix)}, in replay {len(ix2)} ({have.mean()*100:.2f}%); replay decisions (first per mint) {len(rows)}',
       f'all 146 inputs equal: {eq.all(1).sum()} / {len(ix2)} ({eq.all(1).mean()*100:.3f}%)']
for g, cols in (('fp81', C['FP']), ('fast16', C['FAST']), ('new18', NEW), ('fac31', C['F2'])):
    k = [fs.index(c) for c in cols]
    out.append(f'  {g}: rows all equal {eq[:, k].all(1).mean()*100:.3f}%')
bad = (~eq).sum(0)
for c in np.argsort(-bad)[:12]:
    if bad[c]:
        dd = np.abs(Rx[:, c] - Lx[:, c]); dd = dd[np.isfinite(dd)]
        out.append(f'    {fs[c]}: {bad[c]} rows differ, max |d| {dd.max() if len(dd) else "nan-vs-value"}')
m = lgb.Booster(model_file=f'{MD}/f1fix.txt'); mj = json.load(open(f'{MD}/f1fix.json'))
sR = m.predict(Rx); sL = np.array([rows[x]['f1fix']['s'] for x in mi])
alleq = eq.all(1)
out.append(f'score: replay vs python model on the SAME inputs (rows with all inputs equal): max |ds| {np.abs(sR[alleq] - sL[alleq]).max():.3e}; over all rows max |ds| {np.abs(sR - sL).max():.3e}')
cut = mj['cutoff']; pL = sL >= cut; pR = sR >= cut
out.append(f'picks (model {mj["model_day"]}, cut {cut:.6f}): replay {pL.sum()}, model on research inputs {pR.sum()}, both {(pL & pR).sum()}, only replay {(pL & ~pR).sum()}, only research-inputs {(~pL & pR).sum()}')
B = pd.read_parquet(f'{R}/scores/V1F_s1_{D}.parquet').set_index('mint')
pB = (B.s >= B.cut).reindex(mi).to_numpy()
out.append(f'vs research V1F seed-1 (its own model, cut {B.cut.iloc[0]:.6f}): research picks {pB.sum()}, replay picks {pL.sum()}, both {(pL & pB).sum()}, same decision {(pL == pB).mean()*100:.2f}%')
txt = '\n'.join(out); print(txt)
if len(sys.argv) > 4: open(sys.argv[4], 'w').write(txt + '\n')
if len(sys.argv) > 5:
    k = fs.index(sys.argv[5]); b = ~eq[:, k]
    ts = M.ts.to_numpy()[ix2]
    print('differing rows by hour UTC:', pd.Series(((ts[b] % 86400) // 3600)).value_counts().sort_index().to_dict())
    for q in np.nonzero(b)[0][:8]:
        r = rows[mi[q]]
        print(mi[q][:8], 'ts', ts[q], 'dev', r['feats'][FEATURES.index('dev_sol')], 'research', Rx[q, k], 'live', Lx[q, k])
