import pandas as pd, numpy as np
S='/root/.hermes/cache/scratch/earlywarn'
D=pd.read_parquet(f'{S}/trades.parquet'); D=D[D.state=='closed']
D['cls']=np.where(D.ret< -0.4,'rug',np.where(D.ret>0,'win','flat'))
print(D.cls.value_counts())
rug=D[D.cls=='rug'].sample(frac=1,random_state=7); win=D[D.cls=='win'].sample(frac=1,random_state=7); fl=D[D.cls=='flat'].sample(frac=1,random_state=7)
open(f'{S}/ids_test.txt','w').write('\n'.join(list(rug.id[:5])+list(win.id[:5])))
open(f'{S}/ids_rug.txt','w').write('\n'.join(rug.id))
open(f'{S}/ids_win300.txt','w').write('\n'.join(win.id[:300])); open(f'{S}/ids_win_rest.txt','w').write('\n'.join(win.id[300:]))
open(f'{S}/ids_flat150.txt','w').write('\n'.join(fl.id[:150])); open(f'{S}/ids_flat_rest.txt','w').write('\n'.join(fl.id[150:]))
