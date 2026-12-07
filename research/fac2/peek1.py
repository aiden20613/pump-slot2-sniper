import pandas as pd, numpy as np
C='/root/aiden-bot/pipeline-fac/cache'
L=pd.read_parquet(f'{C}/labels.parquet')
print(L.columns.tolist()); print(L.day.max())
D=pd.read_parquet('/root/aiden-bot/research/live/rug_peak.parquet')
print(D.columns.tolist(), len(D), D.day.min(), D.day.max())
X=D.merge(L.drop(columns=['day','lab']),on='mid')
X['new']=(X.lab!='factory')&(X.peak_mc.between(55,72))&(X.t_dump<=6)
for d,g in X.groupby('day'):
    o=g[g.lab=='other_rug']
    print(d, len(g), (g.lab=='factory').sum(), len(o), int(g.new.sum()), o.type2.value_counts().to_dict())
o=X[(X.lab=='other_rug')&(X.day>='2026-11-26')]
print(pd.crosstab(pd.cut(o.peak_mc,[0,45,55,62,66,70,75,85,100,1e9]),pd.cut(o.t_dump,[0,3,4,5,6,8,10,15,30,130])))
f=X[(X.lab=='factory')&(X.day>='2026-11-26')]
print(pd.crosstab(pd.cut(f.peak_mc,[0,45,55,62,66,70,75,85,100,1e9]),pd.cut(f.t_dump,[0,3,4,5,6,8,10,15,30,130])))
cols=['h_creator','h_b01','h_unbought','trig_share','trig_n_sellers','trig_crew_sellers','h_n_unb_sellers','cslot_rel','entry_mc','peak_mc','dump_mc','t_dump','peak_rel','ret','secs']
for nm,g in [('new',X[X.new&(X.day>='2026-11-26')]),('other not new',X[(X.lab=='other_rug')&~X.new&(X.day>='2026-11-26')]),('factory',f)]:
    print(nm,len(g)); print(g[cols].describe(percentiles=[.25,.5,.75]).T[['mean','25%','50%','75%']].round(2).to_string())
