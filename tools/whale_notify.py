#!/usr/bin/env python3
"""aiden-whale-notify: every 10 min posts the whale live bot's (aiden-live-whale) CLOSED real trades of that window
(one compact message) + wallet balance and today's / session totals to the Discord webhook (secrets/fp_webhook.url, 600).
Silent when no trade closed. Read-only on data-live-whale/. State in data-whale-notify/."""
import json, os, time, urllib.request
D = '/root/aiden-bot/data-live-whale'; S = '/root/aiden-bot/data-whale-notify'; os.makedirs(S, exist_ok=True)
URL = open('/root/aiden-bot/secrets/fp_webhook.url').read().strip()
EVERY = 600
def post(msg):
    for k in range(5):
        try:
            urllib.request.urlopen(urllib.request.Request(URL, json.dumps({'content': msg[:1990], 'username': 'whale bot'}).encode(),
                                   {'content-type': 'application/json', 'user-agent': 'aiden-whale-notify'}), timeout=15); return True
        except Exception as e:
            print('post failed', e, flush=True); time.sleep(3 * (k + 1))
    return False
def state():
    try: return json.load(open(f'{D}/state.json'))
    except Exception: return {}
def net_of(t):
    n = t.get('chain_net_sol'); return t.get('net_sol') if n is None else n
def summary(batch, st):
    tl = st.get('today_live') or {}; sn = st.get('session_net_live')
    tn = tl.get('net_sol', tl.get('net')) if isinstance(tl, dict) else None
    n = sum((net_of(t) or 0) for t in batch); w = sum(1 for t in batch if (net_of(t) or 0) > 0)
    head = (f"🐋 **whale bot** {time.strftime('%H:%M', time.gmtime())} UTC | last 10 min: {len(batch)} trades, {w} wins, "
            f"net **{n:+.4f}** SOL\nbalance **{(st.get('balance_sol') or 0):.4f} SOL**")
    if isinstance(tl, dict) and tl: head += f" | today {tl.get('trades', '?')} trades, {tl.get('wins', '?')} wins, net {(tn or 0):+.4f}"
    if sn is not None: head += f" | session {sn:+.4f}"
    if st.get('paused'): head += ' | ⏸ buys paused'
    lines = ['```']
    for t in sorted(batch, key=lambda t: -(net_of(t) or 0)):
        r = (t.get('ret') or 0) * 100
        lines.append(f"{'+' if (net_of(t) or 0) > 0 else '-'} {(t.get('name') or '?')[:22]:22s} {r:+7.1f}%  {(net_of(t) or 0):+.4f}  {(t.get('why') or t.get('state') or '')[:14]}")
        if sum(len(x) for x in lines) > 1500: lines.append(f'... {len(batch)} total'); break
    lines.append('```')
    return head + '\n' + '\n'.join(lines)
f = open(f'{D}/trades.jsonl'); f.seek(0, 2)          # only trades closing from now on
pending = {}; done = set(); last = time.time()
if not os.path.exists(f'{S}/started'): post('🐋 whale bot notifier started: a summary every 10 min when real trades closed.')
open(f'{S}/started', 'w').write(str(time.time()))
while True:
    line = f.readline()
    if line:
        try: t = json.loads(line)
        except Exception: continue
        if t.get('dry') or t.get('probe') or t.get('state') not in ('closed', 'failed', 'stranded'): continue
        if t.get('id') in done: continue
        pending[t.get('id')] = t; continue                # keep the latest row per id (chain net row comes later)
    if time.time() - last >= EVERY:
        last = time.time()
        if pending:
            batch = list(pending.values())
            if post(summary(batch, state())):
                done.update(pending); pending.clear()
    time.sleep(1)
