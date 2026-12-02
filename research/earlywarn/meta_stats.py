import json, glob, numpy as np
m=[json.load(open(f)) for f in glob.glob('/root/.hermes/cache/scratch/earlywarn/sigs/*.meta')]
pre=np.array([x['n_pre'] for x in m]); post=np.array([min(x['n_post'],40) for x in m]); allp=np.array([x['n_post'] for x in m])
print(len(m),'pre mean',pre.mean(),'post(capped) mean',post.mean(),'post raw median',np.median(allp),'trunc',np.mean([x['trunc'] for x in m]))
print('post>20',np.mean(allp>20),'mean min(post,20)',np.minimum(allp,20).mean())
