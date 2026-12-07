"""Late-fill target vs live target on V1F's own picks (seed 1, 30 Oct-2 Dec) -> appended to target_change.txt"""
import numpy as np, pandas as pd
K = '/root/aiden-bot/research/skidea'
Mk = pd.read_parquet('/root/aiden-bot/research/hotfix/ext/cache/meta.parquet', columns=['mint']); y3 = np.load(f'{K}/cache/y3.npy')
Y = pd.read_parquet(f'{K}/picks_s1.parquet'); Y = Y[Y.scorer == 'V1F'].drop_duplicates('mint')
Y['y3'] = pd.Series(y3, index=Mk.mint).reindex(Y.mint).to_numpy()
a = Y.ret.clip(-1, 1).to_numpy(); b = np.clip(Y.y3.to_numpy(), -1, 1)
s = (f'  V1F picks (seed 1) n={len(Y)}: mean ret {a.mean()*100:+.2f}% -> slot-3 {b.mean()*100:+.2f}%, corr {np.corrcoef(a, b)[0,1]:.3f}, '
     f'|diff|>5pt {np.mean(np.abs(a-b) > .05)*100:.1f}%, TP-hit {np.mean(a >= .25)*100:.1f}% -> {np.mean(b >= .25)*100:.1f}%, '
     f'rug {np.mean(a < -.4)*100:.1f}% -> {np.mean(b < -.4)*100:.1f}%, win at slot 2 but < -20% at slot 3: {np.mean((a >= .25) & (b < -.2))*100:.1f}%')
open(f'{K}/target_change.txt', 'a').write(s + '\n'); print(s)
