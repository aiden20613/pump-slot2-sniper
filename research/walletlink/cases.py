"""Step 1: case set. Whales (top 12 by pumped coins 30 Nov-4 Dec + 9ZrCRu/BfHei4 + 5-6 Dec live-whale log),
per whale up to 8 groups (same dev4 + same name = one copy wave), creators of pumped copies (<=10/group) and of
not-pumped copies in the same wave (<=10/group), plus control creators (launches +-60 min, other dev amounts, no whale).
Out: scratch/walletlink/cases.json. run: skadoosh venv python cases.py"""
import json, gzip, glob, os, random, collections
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/walletlink'
T = pd.read_parquet('/root/.hermes/cache/scratch/whale/launch_whale.parquet')
T['dev4'] = T.dev_sol.round(4)
W = T[T.whale & T.w_user.notna()]
rnd = random.Random(7)
top = list(W.w_user.value_counts().index[:12])
for extra in ['BfHei4cKfqxkCKGPQRGu7oAiDUYUqgYLy2Boxu3W6Eb8']:
    if extra not in top: top.append(extra)
whale_dev = set(W.dev4.dropna())
coins = {}  # mint -> dict
def addcoin(mint, creator, ts, name, dev4, role, whale, group, wsol=None, w_ets=None, day=None):
    c = coins.setdefault(mint, dict(mint=mint, creator=creator, ts=int(ts), name=name, dev4=dev4, day=day, roles=[]))
    c['roles'].append(dict(role=role, whale=whale, group=group, w_sol=wsol, w_ets=w_ets))
groups = []
for w in top:
    ww = W[W.w_user == w]
    gs = ww.groupby(['dev4', 'name']).size().sort_values(ascending=False)
    for (d4, nm), n in list(gs.items())[:8]:
        gid = f'{w[:6]}|{d4}|{nm}'
        pumped = ww[(ww.dev4 == d4) & (ww.name == nm)].sort_values('ts')
        days = set(pumped.day)
        same = T[(T.dev4 == d4) & (T.name == nm) & T.day.isin(days)]
        notp = same[~same.mint.isin(pumped.mint)]
        P = pumped.sample(min(10, len(pumped)), random_state=1) if len(pumped) > 10 else pumped
        N = notp.sample(min(10, len(notp)), random_state=1) if len(notp) > 10 else notp
        for r in P.itertuples(): addcoin(r.mint, r.creator, r.ts, r.name, d4, 'pumped', w, gid, r.w_sol, r.w_ets, r.day)
        for r in N.itertuples(): addcoin(r.mint, r.creator, r.ts, r.name, d4, 'copy', w, gid, None, None, r.day)
        # controls: same hours, other dev amounts, no whale
        t0 = pumped.ts.min()
        C = T[(T.ts.between(t0 - 3600, t0 + 3600)) & (~T.dev4.isin(whale_dev)) & (~T.whale) & (T.dev4 > 0)]
        C = C.sample(min(5, len(C)), random_state=1)
        for r in C.itertuples(): addcoin(r.mint, r.creator, r.ts, r.name, r.dev4, 'control', w, gid, None, None, r.day)
        groups.append(dict(gid=gid, whale=w, dev4=d4, name=nm, n_pumped=len(pumped), n_copies=len(same), t0=int(t0)))
# 5-6 Dec from the live whale log (pumped coin = whale.by, copy = decision mint)
cre = {}
for d in ('2026-12-05', '2026-12-06'):
    for f in glob.glob(f'/root/aiden-bot/data-rugrec/{d}/creates.jsonl*'):
        op = gzip.open if f.endswith('.gz') else open
        for l in op(f, 'rt'):
            try: r = json.loads(l)
            except Exception: continue
            cre[r['mint']] = (r['creator'], r['ts'], r['name'])
live_whales = collections.Counter()
L = [json.loads(l) for l in open('/root/aiden-bot/data-live-whale/decisions.jsonl')]
for r in L:
    w = r.get('whale')
    if not w: continue
    live_whales[w['w_user']] += 1
    gid = f"{w['w_user'][:6]}|{w['dev4']}|live"
    for m, role in ((w['by'], 'pumped'), (r['mint'], 'copy')):
        if m in cre:
            c, ts, nm = cre[m]
            addcoin(m, c, ts, nm, w['dev4'], role, w['w_user'], gid, w['w_sol'] if role == 'pumped' else None, w['w_ets'] if role == 'pumped' else None)
    if gid not in {g['gid'] for g in groups}:
        groups.append(dict(gid=gid, whale=w['w_user'], dev4=w['dev4'], name='live', n_pumped=None, n_copies=None, t0=int(r['t0'])))
for w, n in live_whales.most_common():
    if n >= 10 and w not in top: top.append(w)
# controls for live days: random creates same hour as each live group
byhour = collections.defaultdict(list)
for m, (c, ts, nm) in cre.items(): byhour[ts // 3600].append(m)
for g in groups:
    if g['name'] != 'live': continue
    pool = byhour.get(g['t0'] // 3600, [])
    for m in rnd.sample(pool, min(5, len(pool))):
        c, ts, nm = cre[m]
        if m not in coins: addcoin(m, c, ts, nm, None, 'control', g['whale'], g['gid'])
creators = collections.defaultdict(lambda: dict(roles=set(), mints=[]))
for c in coins.values():
    for r in c['roles']:
        creators[c['creator']]['roles'].add(r['role'])
    creators[c['creator']]['mints'].append(c['mint'])
out = dict(whales=top, groups=groups, coins=list(coins.values()),
           creators={k: dict(roles=sorted(v['roles']), mints=v['mints']) for k, v in creators.items()})
json.dump(out, open(f'{S}/cases.json', 'w'))
print('whales', len(top), 'groups', len(groups), 'coins', len(coins), 'creators', len(creators))
print(collections.Counter(r['role'] for c in coins.values() for r in c['roles']))
print(collections.Counter(tuple(v['roles']) for v in out['creators'].values()))
