"""Recover live trade records the engine appended to the replaced (deleted) trades.jsonl inode, via /proc/<pid>/fd."""
import json, os, sys
pid = sys.argv[1]
fd = None
for n in os.listdir(f'/proc/{pid}/fd'):
    try:
        t = os.readlink(f'/proc/{pid}/fd/{n}')
    except OSError:
        continue
    if t.startswith('/root/aiden-bot/data-live/trades.jsonl') and t.endswith('(deleted)'):
        fd = f'/proc/{pid}/fd/{n}'
if not fd:
    print('no deleted trades.jsonl handle'); sys.exit(0)
old = [l for l in open(fd).read().splitlines() if l.strip()]
cur = [l for l in open('/root/aiden-bot/data-live/trades.jsonl').read().splitlines() if l.strip()]
ids = set(json.loads(l)['id'] for l in cur)
new = [l for l in old if json.loads(l)['id'] not in ids]
print('old', len(old), 'cur', len(cur), 'missing', len(new))
for l in new:
    t = json.loads(l); print(' ', t['id'], t.get('name'), t['state'], 'dry' if t.get('dry') else 'LIVE', round(t.get('net_sol') or 0, 4))
if len(sys.argv) > 2 and sys.argv[2] == 'apply':
    with open('/root/aiden-bot/data-live/trades.jsonl', 'a') as f:
        f.write(''.join(x + '\n' for x in new))
    print('appended', len(new))
