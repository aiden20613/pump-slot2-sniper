"""Parity: aiden-live f1-replay --fac-dir (live code) vs the research's own inputs and P on the same F1 picks.
    python check_fac.py REPLAY.jsonl DAY CACHE MODEL.txt [OUT.txt]
Research side: det_prod.load(CACHE) (the research's det.py matrix: float32 launch tables + feats FAST + traces + feats2, s and
margin from the walk-forward F1 seed 1 scores), P = MODEL (the research model of DAY) on those rows.
Live side: the replay's rows with fac != null (F1 picks): feats (81), fast (16), score, cut, fac.inputs (61), fac.p.
Inputs compared after float32 rounding (the model reads float32), NaN == NaN.
"""
import json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, '/root/aiden-bot/learner/fac')
import det_prod  # noqa: E402
from wf import FP, FAST  # noqa: E402

REP, DAY, CACHE, MODEL = sys.argv[1:5]
OUT = sys.argv[5] if len(sys.argv) > 5 else None
FI = [l.strip().strip('",') for l in open('/root/aiden-bot/src/live/facmodel.rs').read().split('pub const FI: [&str; NFI] = [')[1].split('];')[0].replace('\n', ' ').split(',') if l.strip()]
FI = [x.strip().strip('"') for x in FI]
assert len(FI) == 61, len(FI)
import datetime as dt
D0 = int(dt.datetime.fromisoformat(DAY).replace(tzinfo=dt.timezone.utc).timestamp())
rows = []
for l in open(REP):
    r = json.loads(l)
    if r.get('fac') and D0 <= r['t0'] < D0 + 86400:  # picks of DAY's launches (the replay also decides D+1 relay-00's)
        rows.append(r)
R = pd.DataFrame({'mint': [r['mint'] for r in rows], 'p_live': [r['fac']['p'] for r in rows], 'score': [r['score'] for r in rows],
                  'cut': [r['cut'] for r in rows]})
LV = np.array([r['feats'] + r['fast'] + [r['score'], r['score'] - r['cut']] + [np.nan if v is None else v for v in r['fac']['inputs']] for r in rows], float)
lv_names = FP + FAST + ['s', 'margin'] + FI
M, Xm, fs, srs = det_prod.load(CACHE)
days = sorted(set(M.day)); days = [d for d in days if d >= '2026-10-30']
Sc = det_prod.f1_scores(f'{CACHE}/scores' if os.path.exists(f'{CACHE}/scores') else '/root/aiden-bot/pipeline-rug/scores', 1, days).reindex(M.mint)
Xm[:, -2] = Sc.s.to_numpy(); Xm[:, -1] = Sc.s.to_numpy() - Sc.cut.to_numpy()
pos = pd.Series(np.arange(len(M)), index=M.mint)
have = R.mint.isin(pos.index).to_numpy()
idx = pos.reindex(R.mint[have]).to_numpy()
RX = Xm[idx].astype(np.float64)
bst = lgb.Booster(model_file=MODEL)
assert bst.feature_name() == fs
R.loc[have, 'p_res'] = bst.predict(Xm[idx])
R['fac'] = np.nan; R.loc[have, 'fac'] = M.fac.to_numpy()[idx]
# live vector in the model's order
col = {n: i for i, n in enumerate(lv_names)}
LVm = np.stack([LV[:, col[f]] for f in fs], 1)[have].astype(np.float32).astype(np.float64)
eq = (LVm == RX) | (np.isnan(LVm) & np.isnan(RX))
out = [f'{DAY}: {len(R)} F1 picks in the replay, {have.sum()} in the research table (others: re-created / gap / no label)']
rows_eq = eq.all(1)
out.append(f'all 160 inputs equal (float32): {rows_eq.sum()}/{len(rows_eq)} picks = {rows_eq.mean()*100:.1f}%')
groups = {'fp 81': FP, 'fast 16': FAST, 's/margin': ['s', 'margin'], 'traces 29+1': FI[:30], 'new 31': FI[30:]}
for g, names in groups.items():
    ii = [fs.index(n) for n in names]
    out.append(f'  {g:12s}: picks with all equal {eq[:, ii].all(1).mean()*100:6.2f}%')
bad = [(fs[j], int((~eq[:, j]).sum())) for j in range(len(fs)) if (~eq[:, j]).any()]
bad.sort(key=lambda x: -x[1])
out.append('inputs differing on some picks (input: picks): ' + ', '.join(f'{a}: {b}' for a, b in bad[:40]))
H = R[have].copy(); H['rows_eq'] = rows_eq
dp = (H.p_live - H.p_res).abs()
out.append(f'P: max |dP| where all inputs equal {dp[H.rows_eq].max():.3g} ({int(H.rows_eq.sum())} picks); over all picks max {dp.max():.3g}, '
           f'mean {dp.mean():.3g}, |dP| > 0.01 on {int((dp > 0.01).sum())}')
v1 = H.p_live >= 0.3; v2 = H.p_res >= 0.3
out.append(f'veto at 0.3: live {int(v1.sum())}, research {int(v2.sum())}, same decision on {int((v1 == v2).sum())}/{len(H)} picks '
           f'({(v1 == v2).mean()*100:.2f}%); factory rugs among picks {int((H.fac == 1).sum())}')
# examples of differences
ex = []
for j in np.argsort(-(~eq).sum(0))[:8]:
    if (~eq[:, j]).any():
        k = np.nonzero(~eq[:, j])[0][:3]
        ex.append(f'  {fs[j]}: ' + '; '.join(f'{H.mint.iloc[q][:8]} live {LVm[q, j]:.6g} research {RX[q, j]:.6g}' for q in k))
out += ex
txt = '\n'.join(out); print(txt)
if OUT:
    open(OUT, 'w').write(txt + '\n')
    H.assign(dp=dp.values).to_parquet(OUT.replace('.txt', '.parquet'))
