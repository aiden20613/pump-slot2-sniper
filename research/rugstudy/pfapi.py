"""pump.fun frontend API (no auth) for sample creators: profile (/users/{creator}) + created-coins count (+ the newest 50 coins'
created_timestamp, to count coins made before the launch). <= 2 req/s, 5 s timeout. -> scratch/rugstudy/pf_api.jsonl
NOTE: queried ~1 day after the launch; 'count' includes coins created later (we also give n created before t0 among the newest 50)."""
import json, os, time, urllib.request
import pandas as pd
S = '/root/.hermes/cache/scratch/rugstudy'; OUT = f'{S}/pf_api.jsonl'
SM = pd.read_parquet(f'{S}/sample.parquet', columns=['mint', 'creator', 'ts'])
done = set()
if os.path.exists(OUT):
    for l in open(OUT): done.add(json.loads(l)['mint'])
last = [0.0]
def get(u):
    w = last[0] + 0.5 - time.time()
    if w > 0: time.sleep(w)
    last[0] = time.time(); t = time.time()
    try:
        r = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=5)
        return r.status, json.loads(r.read(2_000_000)), round((time.time() - t) * 1000)
    except urllib.error.HTTPError as e: return e.code, None, round((time.time() - t) * 1000)
    except Exception as e: return type(e).__name__, None, round((time.time() - t) * 1000)
for r in SM.itertuples():
    if r.mint in done: continue
    st, u, ms = get('https://frontend-api-v3.pump.fun/users/' + r.creator)
    row = dict(mint=r.mint, creator=r.creator, user_st=st, user_ms=ms)
    if isinstance(u, dict):
        for k in ('username', 'is_pump_user', 'followers', 'following', 'x_username', 'kind', 'is_banned', 'last_username_update_timestamp', 'avatar_decoration'):
            row['u_' + k] = u.get(k)
    st, c, ms = get(f'https://frontend-api-v3.pump.fun/coins-v2/user-created-coins/{r.creator}?limit=50&offset=0&includeNsfw=true')
    row['cc_st'] = st; row['cc_ms'] = ms
    if isinstance(c, dict):
        row['cc_count'] = c.get('count'); cs = c.get('coins') or []
        ts = [x.get('created_timestamp', 0) / 1000 for x in cs]
        row['cc_before'] = sum(1 for t in ts if t < r.ts - 1); row['cc_after'] = sum(1 for t in ts if t > r.ts + 1); row['cc_n'] = len(cs)
        me = [x for x in cs if x.get('mint') == r.mint]
        if me:
            x = me[0]
            for k in ('description', 'twitter', 'telegram', 'website', 'reply_count', 'ath_market_cap', 'is_banned', 'nsfw', 'hidden', 'show_name', 'complete', 'boost_mode', 'mayhem_state', 'tokenized_agent', 'is_cashback_enabled', 'username'):
                row['c_' + k] = x.get(k)
    open(OUT, 'a').write(json.dumps(row) + '\n')
print('done')
