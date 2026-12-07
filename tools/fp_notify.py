#!/usr/bin/env python3
"""aiden-fp-notify: posts each CLOSED real trade of the fp live bot (aiden-live-fp) to a Discord webhook, with the
wallet balance and today's / session totals. Read-only on data-live-fp/. Webhook in secrets/fp_webhook.url (600).
Starts at the END of trades.jsonl (no replay of old trades); remembers posted ids in data-fp-notify/posted.json."""
import json, os, time, urllib.request
D = '/root/aiden-bot/data-live-fp'; S = '/root/aiden-bot/data-fp-notify'; os.makedirs(S, exist_ok=True)
URL = open('/root/aiden-bot/secrets/fp_webhook.url').read().strip()
PF = f'{S}/posted.json'
posted = set(json.load(open(PF))) if os.path.exists(PF) else set()
def post(msg):
    for k in range(5):
        try:
            urllib.request.urlopen(urllib.request.Request(URL, json.dumps({'content': msg[:1900], 'username': 'fp bot'}).encode(),
                                   {'content-type': 'application/json', 'user-agent': 'aiden-fp-notify'}), timeout=15); return True
        except Exception as e:
            print('post failed', e, flush=True); time.sleep(3 * (k + 1))
    return False
def state():
    try: return json.load(open(f'{D}/state.json'))
    except Exception: return {}
def fmt(t, st):
    net = t.get('chain_net_sol'); net = t.get('net_sol') if net is None else net
    tl = st.get('today_live') or {}; sn = st.get('session_net_live')
    tn = tl.get('net_sol', tl.get('net')) if isinstance(tl, dict) else None
    icon = '🟢' if (net or 0) > 0 else '🔴'
    s = (f"{icon} **{t.get('name') or '?'}** ({(t.get('symbol') or '')}) {t.get('why') or t.get('state')}  "
         f"ret {((t.get('ret') or 0) * 100):+.1f}%  net {net if net is not None else 0:+.4f} SOL  size {t.get('size_sol')}\n"
         f"balance **{(st.get('balance_sol') or 0):.4f} SOL**")
    if isinstance(tl, dict) and tl: s += f" | today {tl.get('trades', '?')} trades, {tl.get('wins', '?')} wins, net {(tn or 0):+.4f}"
    if sn is not None: s += f" | session {sn:+.4f}"
    if st.get('paused') or (st.get('weather') or {}).get('paused_now'): s += ' | ⏸ buys paused'
    s += f"\nhttps://solscan.io/token/{t.get('mint')}"
    return s
f = open(f'{D}/trades.jsonl'); f.seek(0, 2)   # only trades closing from now on
pending = {}
post('fp bot notifier started (posts every closed real fp trade + balance).') if not os.path.exists(f'{S}/started') else None
open(f'{S}/started', 'w').write(str(time.time()))
while True:
    line = f.readline()
    if not line:
        now = time.time()
        for i, (t, at) in list(pending.items()):   # wait up to 20 s for the on-chain net (chain_net_sol) row
            if t.get('chain_net_sol') is not None or now - at > 20:
                time.sleep(2 if t.get('chain_net_sol') is None else 0)
                if post(fmt(t, state())): posted.add(i); json.dump(sorted(posted)[-5000:], open(PF, 'w'))
                del pending[i]
        time.sleep(1); continue
    try: t = json.loads(line)
    except Exception: continue
    if t.get('dry') or t.get('probe') or t.get('state') not in ('closed', 'failed', 'stranded'): continue
    i = t.get('id')
    if i in posted: continue
    if i in pending: pending[i] = (t, pending[i][1])
    else: pending[i] = (t, time.time())
