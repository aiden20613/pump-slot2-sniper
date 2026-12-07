import pandas as pd, numpy as np
for v in ('V4t','V4w'):
    a=pd.read_parquet(f'f1fix/cache/scores/{v}_s1_2026-12-02.parquet'); b=pd.read_parquet(f'diversify/cache/scores/{v}_s1_2026-12-02.parquet')
    j=a.merge(b,on='mint'); print(v,len(a),len(b),len(j),'max|ds|',(j.s_x-j.s_y).abs().max(),'cut',a.cut[0],b.cut[0])
