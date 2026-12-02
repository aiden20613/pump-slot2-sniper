import json, re, sys, pandas as pd
key = sys.argv[1]
fold = lambda s: re.sub(r'[^a-z0-9]', '', (s or '').lower())
T = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    t = json.loads(l)
    if not t.get('dry') and not t.get('probe') and key in fold(t.get('name')): T[t['id']] = t
E = pd.read_parquet('/root/aiden-bot/research/protect/data/T_eval.parquet').set_index('id')
D = {}
for l in open('/root/aiden-bot/data-live/decisions.jsonl'):
    d = json.loads(l)
    if d.get('want') and key in fold(d.get('name')): D[d['mint']] = d
tot = 0
for t in sorted(T.values(), key=lambda t: t['opened_at']):
    if t['state'] not in ('closed', 'failed', 'stranded'): continue
    e = E.loc[t['id']] if t['id'] in E.index else None
    n = t.get('chain_net_sol', t.get('net_sol')) or 0; tot += n
    det = '-' if e is None else ('SKIP' if e['A2_0.3'] else ('buy' if e['A2_0.3_scored'] else 'not scored'))
    lab = '-' if e is None else e['lab']
    print(pd.Timestamp(t['opened_at'], unit='s').strftime('%m-%d %H:%M:%S'), t['mint'][:8], f"size {t['size_sol']:.4f}", f"ret {t['ret']*100:+5.0f}%", f"net {n:+.4f}", f"label {lab}", f"rug_p {(D.get(t['mint']) or {}).get('rug_p')}", f"detector {det}")
print('total', round(tot, 4), 'trades', len(T))
