import pandas as pd, numpy as np, os
os.environ['SEEDS']='1,2,3,4'
import eval as E
# FT q98 line per day vs 0.025
F=E.scores('V1F',1); F['new']=(E.NM.reindex(F.index).fillna(0)==0).to_numpy()
dq=F[F.new].groupby('day').s.quantile(.98).shift(1)
print('FT q98 line (seed1) median %.4f min %.4f max %.4f' % (dq.median(), dq.min(), dq.max()))
D=pd.read_csv('daily_final.csv'); D=D[D.main=='FIX']
v=D[D.cand=='V1F_FIX'].groupby('day').sol.mean()
for c,sz in (('FT_q98',0.085),('FT_fix0.015',0.085),('V4t99',0.065),('base',0.065),('ens',0.065)):
    x=D[(D.cand==c)&np.isclose(D['size'],sz)].groupby('day').sol.mean().reindex(v.index).fillna(0)
    worst=v.nsmallest(5).index
    print(c, 'corr(mean of seeds daily)', round(np.corrcoef(v,x)[0,1],2), '| V1F 5 worst days:', ' '.join(f'{d[5:]} V1F {v[d]:+.2f} cand {x[d]:+.2f}' for d in worst))
