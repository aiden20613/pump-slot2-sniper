"""Sanity: walk-forward base seed 1 picks vs the paper bot's real fp decisions (trades + paused) on the same days."""
import json, glob, pandas as pd
R = '/root/aiden-bot/research/rugmem'
live = {}
for f in ('/root/aiden-bot/data/trades.jsonl', '/root/aiden-bot/data/paused.jsonl'):
    for l in open(f):
        t = json.loads(l)
        if t.get('model') == 'fp': live[t['mint']] = t['ts']
L = pd.DataFrame({'mint': list(live), 'ts': list(live.values())})
L['day'] = pd.to_datetime(L.ts, unit='s').dt.strftime('%Y-%m-%d')
S = pd.concat([pd.read_parquet(f) for f in glob.glob(f'{R}/scores/base_s1_*.parquet')])
B = S[S.s >= S.cut]
for d in sorted(set(L.day) & set(S.day)):
    l = set(L[L.day == d].mint); b = set(B[B.day == d].mint); a = set(S[S.day == d].mint)
    l_in = l & a
    print(d, f'live fp {len(l)} (in table {len(l_in)}), backtest {len(b)}, both {len(l_in & b)} '
             f'= {len(l_in & b) / max(len(l_in), 1) * 100:.0f}% of live, cuts {S[S.day == d].cut.iloc[0]:.5f}')
m = json.load(open('/root/aiden-bot/models/meta.json')); print('live meta last_day', m['last_day'], 'fp cutoff', m['models']['fp']['cutoff'])
