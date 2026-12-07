"""What happened inside F1 on 2 Dec: (1) rug rate by score bucket today vs 24-30 Nov (is high score = more rugs now?),
(2) SHAP (pred_contrib) of today's picks: which inputs pushed rugged picks above the cutoff, vs winning picks, vs 24-25 Nov picks."""
import json, numpy as np, pandas as pd, lightgbm as lgb, glob
B = lgb.Booster(model_file='/root/aiden-bot/models-live/f1.txt')
J = json.load(open('/root/aiden-bot/models-live/f1.json'))
names = J.get('feature_names') or B.feature_name()
R = [json.loads(l) for l in open('/root/aiden-bot/research/live/replay_1202.jsonl')]
O = {}
for l in open('/root/aiden-bot/data/outcomes.jsonl'):
    o = json.loads(l)
    if o['ts'] >= 1796169600 - 300: O[o['mint']] = o['ret']
X = np.array([[np.nan if v is None else v for v in (r['feats'] + r['fast'])] for r in R], dtype=float)
s = np.array([r['score'] for r in R]); cut = R[0]['cut']; ret = np.array([O.get(r['mint'], np.nan) for r in R])
ok = ~np.isnan(ret)
print(f"2 Dec: {len(R)} launches scored, {ok.sum()} with result; check model == replay score: max diff {np.abs(B.predict(X[:200]) - s[:200]).max():.1e}")
# (1) rug rate by score bucket, today vs history (stored walk-forward F1 seed1 + meta ret)
M = pd.read_parquet('/root/aiden-bot/research/f1fix/cache/meta.parquet', columns=['mint', 'ret']).drop_duplicates('mint').set_index('mint').ret
H = []
for d in ['2026-11-24', '2026-11-25', '2026-11-26', '2026-11-27', '2026-11-28', '2026-11-29', '2026-11-30', '2026-12-01']:
    f = (f'/root/aiden-bot/research/exits3/cache/scores/STORED_s1_{d}.parquet' if d <= '2026-11-29' else f'/root/aiden-bot/research/fac2/cache/scores/F1_s1_{d}.parquet')
    if d <= '2026-11-25': f = f'/root/aiden-bot/research/rugwave/scores/F1_s1_{d}.parquet'
    x = pd.read_parquet(f); x['m'] = x.s - x.cut; x['ret'] = x.mint.map(M); H.append(x.dropna(subset=['ret']))
H = pd.concat(H)
T = pd.DataFrame({'m': s - cut, 'ret': ret}).dropna()
bins = [-9, -0.02, 0, 0.0065, 0.0155, 0.0292, 0.0549, 9]; lab = ['<-0.02', '-0.02..0 (just below)', '0..0.0065 (0.5x)', '..0.0155 (1x)', '..0.0292 (1x)', '..0.0549 (1x)', '>0.0549 (2x)']
print('\nrug% and avg ret by score margin (score - cutoff):   24 Nov-1 Dec  |  2 Dec')
for (a, b), L in zip(zip(bins[:-1], bins[1:]), lab):
    h = H[(H.m > a) & (H.m <= b)]; t = T[(T.m > a) & (T.m <= b)]
    print(f"  {L:24s} n {len(h):6d} rug {np.mean(h.ret<-.4)*100:4.0f}% avg {h.ret.mean()*100:+5.1f}%  |  n {len(t):5d} rug {np.mean(t.ret<-.4)*100 if len(t) else 0:4.0f}% avg {t.ret.mean()*100 if len(t) else 0:+5.1f}%")
# (2) SHAP for today's picks
P = (s >= cut) & ok
C = B.predict(X[P], pred_contrib=True)[:, :-1]
rug = ret[P] < -0.4; win = ret[P] > 0
d = C[rug].mean(0) - C[win].mean(0)
print(f"\ntoday's picks: {P.sum()} (rugs {rug.sum()}, winners {win.sum()}). Inputs that push RUGGED picks up MORE than winners (mean SHAP rug - win):")
for i in np.argsort(-d)[:12]:
    print(f"  {names[i]:22s} rug {C[rug, i].mean():+.4f}  win {C[win, i].mean():+.4f}  diff {d[i]:+.4f}   value rug median {np.nanmedian(X[P][rug, i]):.3g} vs win {np.nanmedian(X[P][win, i]):.3g}")
print('\nbiggest average push on ALL today picks (mean SHAP):')
for i in np.argsort(-C.mean(0))[:10]:
    print(f"  {names[i]:22s} {C[:, i].mean():+.4f}")
