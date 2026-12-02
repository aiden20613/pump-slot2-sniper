"""Gain importance of the creator inputs (seed 1 models, mean share over the 24 daily retrains) + rank among all inputs."""
import glob, pandas as pd, sys
sys.path.insert(0, '/root/aiden-bot/research/creator')
from build import NEW
R = '/root/aiden-bot/research/creator'
out = []
for v in ('G', 'H'):
    I = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'{R}/imp_{v}_*.parquet'))])
    sh = I.div(I.sum(axis=1), axis=0) * 100
    m = sh.mean().sort_values(ascending=False)
    rank = m.rank(ascending=False).astype(int)
    out.append(pd.DataFrame({f'{v}_gain_%': m[NEW].round(2), f'{v}_rank_of_{len(m)}': rank[NEW]}))
    print(f'{v}: creator inputs total {m[NEW].sum():.1f}% of gain; top 10 overall: ' +
          ', '.join(f'{k} {x:.1f}%' for k, x in m.head(10).items()))
T = pd.concat(out, axis=1).sort_values('G_gain_%', ascending=False)
T.to_csv(f'{R}/importance_new.csv'); print(T.to_string())
