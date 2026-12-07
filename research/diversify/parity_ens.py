import pandas as pd, numpy as np
a=pd.read_parquet('stackfp/cache/scores/ens_s1_2026-11-29.parquet'); b=pd.read_parquet('diversify/cache/scores/ens_s1_2026-11-29.parquet')
j=a.merge(b,on='mint'); print(len(a),len(b),len(j)); ok=j.s_x.notna()&j.s_y.notna()
print('corr',np.corrcoef(j.s_x[ok],j.s_y[ok])[0,1],'max|ds|',(j.s_x-j.s_y)[ok].abs().max(),'cut99',a.cut99[0],b.cut99[0])
pa=j.s_x>=j.cut99_x; pb=j.s_y>=j.cut99_y; print('top1 picks',pa.sum(),pb.sum(),'both',(pa&pb).sum())
