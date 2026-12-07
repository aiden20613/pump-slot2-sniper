"""2 NEW causal inputs (known at end of slot 1, td = ts + 1): the CREATOR wallet's history of machine rugs.
Involvement = the wallet was the creator or a slot 0-1 buyer of an earlier launch; that launch's result is visible at labels.vis.
 cr_mrugs      earlier visible MACHINE rugs (old factory + v2) the creator wallet was involved in
 cr_mrugshare  cr_mrugs / earlier visible launches it was involved in (NaN if none)
Why: v2 dumps come from ONE slot-0 wallet that is the creator in ~40% of coins (fw_* counts only non-creator early buyers),
and the same wallet repeats (one wallet dumped 354 coins 20 Nov-1 Dec). Live: the creator is known at create, history = state lookup.
-> cache_m/crhist.parquet (mid, mint, cr_mrugs, cr_mrugshare)"""
import glob, numpy as np, pandas as pd
C = '/root/aiden-bot/pipeline-fac/cache'; O = '/root/aiden-bot/research/fac2/cache_m'
Lb = pd.read_parquet(f'{O}/labels.parquet', columns=['mid', 'mint', 'ts', 'fac', 'vis'])
n = len(Lb); ts = Lb.ts.to_numpy(float); vis = Lb.vis.to_numpy(float); mach = (Lb.fac.to_numpy() == 1)
cre = pd.concat([pd.read_parquet(f, columns=['mint', 'creator']) for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/*.parquet'))]).drop_duplicates('mint')
crm = Lb[['mint']].merge(cre, on='mint', how='left').creator.to_numpy(object)
TR = pd.concat([d for d in (pd.read_parquet(f, columns=['mid', 'is_buy', 'user']) for f in sorted(glob.glob(f'{C}/x/tr_*.parquet'))) if len(d)], ignore_index=True)
TR['mid'] = TR.mid.astype(np.int64); TR = TR[(TR.is_buy == 1) & (TR.mid < n)][['mid', 'user']]
I = pd.concat([TR, pd.DataFrame({'mid': np.arange(n), 'user': crm})]).dropna().drop_duplicates()
del TR
I = I[np.isfinite(vis[I.mid.to_numpy()])]
I['t'] = vis[I.mid.to_numpy()]; I['m'] = mach[I.mid.to_numpy()].astype(np.int64)
I = I.sort_values(['user', 't']).reset_index(drop=True)
I['cn'] = I.groupby('user').cumcount() + 1; I['cm'] = I.groupby('user').m.cumsum()
Q = pd.DataFrame({'mid': np.arange(n), 'user': crm, 't': ts + 1 - 1e-6}).dropna()
Q = Q.sort_values('t'); E = I[['user', 't', 'cn', 'cm']].sort_values('t')
M = pd.merge_asof(Q, E, on='t', by='user', direction='backward', allow_exact_matches=False).set_index('mid').reindex(np.arange(n))
out = pd.DataFrame({'mid': np.arange(n), 'mint': Lb.mint})
out['cr_mrugs'] = M.cm.fillna(0).to_numpy()
out['cr_mrugshare'] = np.where(M.cn.fillna(0).to_numpy() > 0, M.cm.to_numpy() / M.cn.to_numpy(), np.nan)
out.to_parquet(f'{O}/crhist.parquet')
print(out.describe().T.to_string()); print('share with cr_mrugs>0', (out.cr_mrugs > 0).mean())
