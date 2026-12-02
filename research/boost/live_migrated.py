"""Our live bot's sales of coins that graduated while held (sale.reason 'migrated: Jupiter'). Read-only."""
import json, collections
R = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    try: r = json.loads(l)
    except Exception: continue
    if r.get('dry') is False or r.get('dry') is None: R[r.get('id')] = r   # keep the last row per id
C = [r for r in R.values() if r.get('state') == 'closed']
M = [r for r in C if 'migrat' in str((r.get('sale') or {}).get('reason', '')).lower()]
print('closed live', len(C), 'migrated sales', len(M))
for r in M:
    s = r.get('sale') or {}
    net = r.get('chain_net_sol', r.get('net_sol'))
    size = r.get('size_sol')
    print(r.get('mint', '')[:10], 'opened', r.get('opened_at'), 'size', size, 'net', net,
          'ret', round(net / size * 100, 1) if net is not None and size else None, 'trigger_x', s.get('trigger_x'),
          'reason', s.get('reason'), 'ms', s.get('ms'))
