import json, glob, os, pandas as pd
S='/root/.hermes/cache/scratch/earlywarn'
T=pd.read_parquet(f'{S}/trades.parquet').set_index('id')
x=[]
for f in glob.glob(f'{S}/sigs/*.meta'):
    m=json.load(open(f)); tid=os.path.basename(f)[:-5]; r=T.loc[tid]
    x.append(dict(cls='rug' if r.ret<-0.4 else ('win' if r.ret>0 else 'flat'),extra=max(0,m['n_post']-m.get('maxpost',40)),n_post=m['n_post'],pre=m['n_pre']))
D=pd.DataFrame(x); print(D.groupby('cls').agg(n=('extra','size'),extra=('extra','sum'),post=('n_post','sum'),pre=('pre','sum'),maxextra=('extra','max')))
