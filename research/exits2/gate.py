"""Gate: sim2 BASE (+30/-20/120 s) vs the stored launch-table ret, all launches, per day."""
import glob, numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/exits2'
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'day', 'ret', 'gap', 'why'])
rows = []
for f in sorted(glob.glob(f'{S}/sim/*.parquet')):
    day = f[-18:-8]; R = pd.read_parquet(f); t = T[T.day == day].merge(R, on='mid', how='left')
    ok = t.ret.notna() & ~t.gap.fillna(False)
    t = t[ok]; d = (t.ret_BASE - t.ret).abs()
    rows.append(dict(day=day, n=len(t), has_path=t.ret_BASE.notna().mean(), eq=(d < 1e-9).sum() / t.ret_BASE.notna().sum(),
                     near=(d < 1e-3).sum() / t.ret_BASE.notna().sum(), big=(d > 0.05).sum() / t.ret_BASE.notna().sum(), nopath_ret_mean=t[t.ret_BASE.isna()].ret.mean(),
                     mA=t.ret_A.mean(), mB=t.ret_B.mean(), mC=t.ret_C.mean(), mD=t.ret_D.mean(), mBASE=t.ret_BASE.mean(), mstored=t.ret.mean()))
R = pd.DataFrame(rows); print('ALL days: share |diff|<1e-9 %.4f, <0.1pt %.4f, >5pt %.4f' % ((R['eq']*R.n*R.has_path).sum()/(R.n*R.has_path).sum(), (R['near']*R.n*R.has_path).sum()/(R.n*R.has_path).sum(), (R['big']*R.n*R.has_path).sum()/(R.n*R.has_path).sum())); pd.set_option('display.width', 250); print(R.round(4).to_string())
R.to_csv('/root/aiden-bot/research/exits2/gate.csv', index=False)
