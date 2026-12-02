"""Stability over days: rug rate and mean ret of busy starts (>= 8 SOL in curve at slot 1) by mtx_max (max trade events in one tx,
slot 0-1, from the launch tables) and by tip_lamports==0, per day. Plus F1 top-2% picks (rugwave F1_s1 scores) where available."""
import pandas as pd, numpy as np, glob, os
rows = []
for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-11-*.parquet')):
    d = os.path.basename(f)[:10]
    L = pd.read_parquet(f, columns=['mint', 's_rsr_sol', 'ret', 'mtx_max', 'fp_n_tip', 'fp_tip', 'tip_lamports', 'gap'])
    L = L[(L.s_rsr_sol >= 8) & (L.gap == 0)] if L.gap.dtype != bool else L[(L.s_rsr_sol >= 8) & (~L.gap)]
    L['rug'] = L.ret < -0.4
    sc = f'/root/aiden-bot/research/rugwave/scores/F1_s1_{d}.parquet'
    pk = None
    if os.path.exists(sc):
        s = pd.read_parquet(sc); pk = set(s[s.s >= s.cut].mint)
    for nm, m in (('notip', L.fp_n_tip.fillna(0) == 0), ('tip', L.fp_n_tip.fillna(0) > 0)):
        g = L[m]; r = dict(day=d, grp=nm, n=len(g), rug=g.rug.mean(), ret=g.ret.mean())
        if pk is not None:
            gp = g[g.mint.isin(pk)]; r.update(pick_n=len(gp), pick_rug=gp.rug.mean() if len(gp) else np.nan, pick_ret=gp.ret.mean() if len(gp) else np.nan)
        rows.append(r)
R = pd.DataFrame(rows)
pd.set_option('display.width', 200)
print(R.pivot(index='day', columns='grp', values=['n', 'rug', 'ret', 'pick_n', 'pick_rug', 'pick_ret']).round(3).to_string())
R.to_csv('/root/.hermes/cache/scratch/rugstudy/tip_days.csv', index=False)
