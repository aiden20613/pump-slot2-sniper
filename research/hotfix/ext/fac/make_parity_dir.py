"""Parity model dirs for aiden-live f1-replay --fac-dir: the research model of trading day D (det_prod.py --pred, trained on days
< D-1 from the research29 cache = the research's own tables), the research's program-id map, and fac_state.bin as of D 00:00.
    python make_parity_dir.py CACHE DAY OUTDIR MODELFILE
"""
import glob, hashlib, json, os, subprocess, sys, datetime as dt
import numpy as np, pandas as pd
sys.path.insert(0, "/root/aiden-bot/research/hotfix/ext/fac"); from facenv import LFILES  # noqa: E402
F, D, OUT, MF = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
U = int(dt.datetime.fromisoformat(D).replace(tzinfo=dt.timezone.utc).timestamp())
# feats2.py's program map (same code)
Lb = pd.read_parquet(f'{F}/labels.parquet', columns=['mid', 'mint'])
n = len(Lb)
cre = pd.concat([pd.read_parquet(f, columns=['mint', 'creator']) for f in LFILES]).drop_duplicates('mint')
crm = Lb[['mint']].merge(cre, on='mint', how='left').creator.to_numpy(object)
TR = pd.concat([d for d in (pd.read_parquet(f, columns=['mid', 'rel', 'sig', 'ei', 'is_buy', 'sol', 'user', 'outer']) for f in sorted(glob.glob(f'{F}/x/tr_*.parquet'))) if len(d)],
               ignore_index=True)
TR['mid'] = TR.mid.astype(np.int64); TR = TR.drop_duplicates(['sig', 'ei'])
TR = TR[TR.mid < n]
TR['cr'] = crm[TR.mid.to_numpy()]
B = TR[(TR.is_buy == 1) & (TR.user != TR.cr)].reset_index(drop=True)
nw = B.groupby(['mid', 'sig']).user.nunique().rename('ntxw').reset_index()
B = B.merge(nw, on=['mid', 'sig'], how='left')
M = B[B.ntxw >= 2]
top = M.groupby('mid').outer.agg(lambda s: s.fillna('?').value_counts().index[0])
progs = top.value_counts(); pid = {p: i for i, p in enumerate(progs.index)}
mo = top.map(pid).reindex(np.arange(n)).to_numpy()
programs = {str(p_): [int(i), int((mo == i).sum())] for p_, i in pid.items()}
subprocess.run([sys.executable, '/root/aiden-bot/research/hotfix/ext/fac/fac_state.py', '--cache', F, '--until', str(U), '--out', f'{OUT}/fac_state.bin'], check=True)
txt = open(MF).read()
feats = [l for l in txt.splitlines() if l.startswith('feature_names=')][0].split('=', 1)[1].split(' ')
open(f'{OUT}/fac.txt', 'w').write(txt)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
json.dump(dict(model='fac', variant='busy_full', file='fac.txt', sha256=sha(f'{OUT}/fac.txt'), features=feats, n_features=len(feats), threshold=0.3,
               model_day=(dt.date.fromisoformat(D) - dt.timedelta(days=1)).isoformat(), trading_day=D, state_file='fac_state.bin',
               state_sha256=sha(f'{OUT}/fac_state.bin'), state_until=U, programs=programs, parity=True), open(f'{OUT}/fac.json', 'w'), indent=1)
print('parity dir', OUT, len(feats), 'inputs', len(programs), 'programs')
