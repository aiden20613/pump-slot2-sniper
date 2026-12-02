"""F1 picks (rugwave walk-forward scores, 4 seeds, s >= q98 cut, 30 Oct-25 Nov) + live F1 'want' picks of 26 Nov
-> picks.parquet (seed, mint, day, ts, s, cut, ret, secs, why, slot) and targets.parquet (unique mint, slot, ts, mid)."""
import glob, json, numpy as np, pandas as pd
R = '/root/aiden-bot/research/rugwave'; O = '/root/aiden-bot/research/exits'; S = '/root/.hermes/cache/scratch/exits'
import os; os.makedirs(S, exist_ok=True)
X = pd.read_parquet(f'{R}/feats.parquet', columns=['mint', 'ts', 'recreated', 'ret', 'secs'])
X = X[~X.recreated].drop(columns='recreated').drop_duplicates('mint').set_index('mint')
P = []
for f in glob.glob(f'{R}/scores/F1_s*_*.parquet'):
    seed = int(f.split('_s')[1].split('_')[0]); d = pd.read_parquet(f); d = d[d.s >= d.cut]; d['seed'] = seed; P.append(d)
P = pd.concat(P).join(X, on='mint')
# 26 Nov: the live bot's own F1 picks (want = score >= cut, before risk gates); seed label 0 = live model
rows = []
with open('/root/aiden-bot/data-live/decisions.jsonl') as fh:
    for line in fh:
        if '"want":true' not in line: continue
        r = json.loads(line)
        if r.get('model') != 'f1' or r.get('score') is None: continue
        rows.append(dict(mint=r['mint'], ts=r['t0'], s=r['score'], cut=r['cut_q98'], cut99=np.nan))
L = pd.DataFrame(rows).drop_duplicates('mint')
L['day'] = pd.to_datetime(L.ts, unit='s').dt.strftime('%Y-%m-%d'); L = L[L.day == '2026-11-26']; L['seed'] = 0
lt = pd.read_parquet('/root/aiden-bot/pipeline/launches/2026-11-26.parquet', columns=['mint', 'ret', 'secs', 'slot'])
L = L.merge(lt[['mint', 'ret', 'secs']], on='mint', how='left')
P = pd.concat([P, L], ignore_index=True)
# launch slot from pipeline launch tables
sl = pd.concat([pd.read_parquet(f, columns=['mint', 'slot', 'ts', 'why', 'hole'])
                for f in sorted(glob.glob('/root/aiden-bot/pipeline/launches/2026-1[01]-*.parquet')) if f[-18:-8] >= '2026-10-29'])
sl = sl.drop_duplicates('mint').set_index('mint')
P = P.join(sl[['slot', 'why', 'hole']], on='mint')
print('picks', len(P), 'by seed', P.seed.value_counts().sort_index().to_dict(), 'no slot', P.slot.isna().sum(), 'no ret', P.ret.isna().sum())
P.to_parquet(f'{O}/picks.parquet')
T = P.drop_duplicates('mint')[['mint', 'slot', 'ts']].reset_index(drop=True); T['mid'] = np.arange(len(T), dtype=np.int32)
T.to_parquet(f'{S}/targets.parquet'); print('unique mints', len(T), P.day.min(), P.day.max())
