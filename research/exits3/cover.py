"""Relay coverage per hour: which launch hours lack a clean relay file (missing or corrupt) -> scratch/exits2/cover.parquet
(mid, covered). covered = launch hour file present without error AND (next-hour file clean OR launch minute < 55)."""
import glob, json, os, numpy as np, pandas as pd
S = '/root/aiden-bot/research/exits3/cache'
clean = {}
for f in glob.glob(f'{S}/tr/*.json'):
    j = json.load(open(f)); clean[os.path.basename(f)[:-5]] = (j['err'] == '')
bad = sorted(k for k, v in clean.items() if not v); print('corrupt files', len(bad), bad)
T = pd.read_parquet(f'{S}/targets.parquet', columns=['mid', 'ts', 'day'])
t = pd.to_datetime(T.ts, unit='s')
h = t.dt.strftime('%Y-%m-%d_%H'); h1 = (t + pd.Timedelta(hours=1)).dt.strftime('%Y-%m-%d_%H')
c0 = h.map(lambda k: clean.get(k, False)); c1 = h1.map(lambda k: clean.get(k, False))
T['covered'] = c0 & (c1 | (t.dt.minute < 55))
print('uncovered launches', (~T.covered).sum(), 'by day', T[~T.covered].day.value_counts().sort_index().to_dict())
T[['mid', 'covered']].to_parquet(f'{S}/cover.parquet')
