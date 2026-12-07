"""Step 3: whale <-> creator links on STRICT edges (edges.py). Direct links, 2-hop via one private middle wallet,
and BFS up to 4 hops on strong edges only. Hubs (not proof, never walked through): busy wallets (1,000 txs < 6 h),
program-owned accounts, or any middle wallet that also touches >= 2 control creators.
Out: research/walletlink/{pairs_strict.csv, direct_links.csv, middles.csv, summary_links.txt}; scratch links_strict.json"""
import json, collections, csv, os
S = '/root/.hermes/cache/scratch/walletlink'; OUT = '/root/aiden-bot/research/walletlink'
C = json.load(open(f'{S}/cases.json'))
WH = C['whales']; whs = set(WH); CR = C['creators']
coin = {c['mint']: c for c in C['coins']}
meta = json.load(open(f'{S}/hist_meta.json'))
STRENGTH = dict(cosign='strong', paid_by='strong', sol_in='strong', sol_out='strong', close_in='strong', rent_to='strong',
                airdrop_fp='strong', delta_in='medium', tok_in='medium', tok_out='medium', ata_by='medium', ata_for='medium',
                airdrop_from='weak')
prog = set()
for l in open(f'{S}/nodes.jsonl'):
    r = json.loads(l)
    if r.get('kind') == 'program_owned': prog.add(r['addr'])
role = {c: ('pumped' if 'pumped' in v['roles'] else 'copy' if 'copy' in v['roles'] else 'control') for c, v in CR.items()}
for w in WH: role[w] = 'whale'
seeds = set(role)
adj = collections.defaultdict(dict)  # a -> b -> list of edge dicts
for l in open(f'{S}/edges_strict.jsonl'):
    e = json.loads(l)
    a, b = e['a'], e['b']
    if a == b: continue
    adj[a].setdefault(b, []).append(e); adj[b].setdefault(a, []).append(e)
def pstrength(es):
    s = {STRENGTH[e['kind']] for e in es}
    return 'strong' if 'strong' in s else 'medium' if 'medium' in s else 'weak'
# middle-wallet profile
prof = {}
for x, nb in adj.items():
    if x in seeds: continue
    c = collections.Counter(role[y] for y in nb if y in seeds)
    if sum(c.values()) >= 2: prof[x] = c
JITO = {'96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5', 'HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe', 'Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY',
        'ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49', 'DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh', 'ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt',
        'DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL', '3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT'}
hub = set(prog) | JITO | {a for a, m in meta.items() if m.get('busy') and a not in seeds}
hub |= {x for x, c in prof.items() if c['control'] >= 2}
# creators per whale (from that whale's groups)
mine = collections.defaultdict(lambda: collections.defaultdict(set))
for cc in C['coins']:
    for r in cc['roles']: mine[r['whale']][r['role']].add(cc['creator'])
for w in WH:
    mine[w]['copy'] -= mine[w]['pumped']; mine[w]['control'] -= mine[w]['pumped'] | mine[w]['copy']
def best_ev(es):
    return sorted(es, key=lambda e: ({'strong': 0, 'medium': 1, 'weak': 2}[STRENGTH[e['kind']]], e['bt'] or 0))[0]
# BFS (strong edges only through non-hub, non-seed middles); direct edge any strength recorded separately
rows = []; direct_rows = []; links = {}
for w in WH:
    dist = {w: 0}; par = {w: None}; q = collections.deque([w])
    while q:
        x = q.popleft()
        if dist[x] >= 4 or (x != w and x in seeds): continue
        for y, es in adj[x].items():
            if y in dist or pstrength(es) != 'strong': continue
            if y not in seeds and y in hub: continue
            dist[y] = dist[x] + 1; par[y] = x; q.append(y)
    for rl in ('pumped', 'copy', 'control'):
        for c in mine[w][rl]:
            d = adj[w].get(c)
            if d:
                ev = best_ev(d)
                direct_rows.append(dict(whale=w, creator=c, role=rl, kinds=','.join(sorted({e['kind'] for e in d})), strength=pstrength(d),
                                        sig=ev['sig'], bt=ev['bt'], sol=ev['sol'], n=sum(e['n'] for e in d)))
            hops = dist.get(c); path = None
            if hops is not None:
                path = [c]
                while par[path[-1]] is not None: path.append(par[path[-1]])
                path = path[::-1]
                links[f'{w}|{c}'] = [dict(a=a, b=b, kinds=sorted({e['kind'] for e in adj[a][b]}), **{k: best_ev(adj[a][b])[k] for k in ('sig', 'bt', 'sol', 'kind')})
                                     for a, b in zip(path, path[1:])]
            rows.append(dict(whale=w, creator=c, role=rl, direct=pstrength(d) if d else '', hops=hops, path=' > '.join(path) if path else ''))
with open(f'{OUT}/pairs_strict.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
with open(f'{OUT}/direct_links.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(direct_rows[0])); wr.writeheader(); wr.writerows(direct_rows)
mids = []
for x, c in prof.items():
    mids.append(dict(addr=x, whales=c['whale'], pumped=c['pumped'], copy=c['copy'], control=c['control'], hub=x in hub,
                     busy=bool(meta.get(x, {}).get('busy')), fetched=x in meta, n_tx=meta.get(x, {}).get('n')))
mids.sort(key=lambda m: -(m['whales'] * 100 + m['pumped'] + m['copy']))
with open(f'{OUT}/middles.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(mids[0])); wr.writeheader(); wr.writerows(mids)
json.dump(dict(links=links, hubs=sorted(hub)), open(f'{S}/links_strict.json', 'w'))
# summary
lines = [f"{'whale':10s} {'role':8s} {'n':>4s} {'direct':>6s} {'d.strong':>8s} {'<=2 hops':>8s} {'<=3':>5s} {'<=4':>5s}"]
tot = collections.defaultdict(lambda: [0, 0, 0, 0])
for w in WH:
    for rl in ('pumped', 'copy', 'control'):
        R = [r for r in rows if r['whale'] == w and r['role'] == rl]
        n = len(R); dl = sum(1 for r in R if r['direct']); ds = sum(1 for r in R if r['direct'] == 'strong')
        h = [r['hops'] for r in R]
        f = lambda k: sum(1 for x in h if x is not None and x <= k)
        lines.append(f"{w[:10]} {rl:8s} {n:4d} {dl:6d} {ds:8d} {f(2):8d} {f(3):5d} {f(4):5d}")
        t = tot[rl]; t[0] += n; t[1] += ds; t[2] += f(2); t[3] += f(4)
lines.append('')
for rl, t in tot.items():
    lines.append(f"ALL {rl:8s} pairs {t[0]:4d}  direct strong {t[1]:4d} ({100*t[1]/max(1,t[0]):.0f}%)  <=2 hops {t[2]:4d} ({100*t[2]/max(1,t[0]):.0f}%)  <=4 hops {t[3]:4d} ({100*t[3]/max(1,t[0]):.0f}%)")
# whales with >= 1 linked pumped creator
wl = [w for w in WH if any(r['whale'] == w and r['role'] == 'pumped' and r['hops'] is not None and r['hops'] <= 2 for r in rows)]
wd = [w for w in WH if any(r['whale'] == w and r['role'] == 'pumped' and r['direct'] == 'strong' for r in rows)]
lines.append(f"whales with >=1 pumped creator linked (<=2 hops strong): {len(wl)}/{len(WH)}; direct strong: {len(wd)}/{len(WH)}")
lines.append(f"hubs excluded: {len(hub)}")
open(f'{OUT}/summary_links.txt', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))

# components: whales + creators joined by <=2-hop strong links (whale-creator) and whale-whale links
par = {}
def f(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
def u(a, b): par[f(a)] = f(b)
for r in rows:
    if r['hops'] is not None and r['hops'] <= 2: u(r['whale'], r['creator'])
ww = []
for i, a in enumerate(WH):
    for b in WH[i + 1:]:
        if b in adj[a] and pstrength(adj[a][b]) == 'strong': u(a, b); ww.append((a, b, 'direct', best_ev(adj[a][b])['sig'])); continue
        mids = [x for x in adj[a] if x in adj[b] and x not in hub and x not in seeds and pstrength(adj[a][x]) == 'strong' and pstrength(adj[b][x]) == 'strong']
        if mids: u(a, b); ww.append((a, b, f'{len(mids)} shared co-signers/funders', best_ev(adj[a][mids[0]])['sig'] + ' / ' + best_ev(adj[b][mids[0]])['sig']))
comp = collections.defaultdict(list)
for w in WH: comp[f(w)].append(w)
extra = ['', 'whale-whale links (strong, <=2 hops):'] + [f'  {a[:8]} - {b[:8]}: {k}  ev {s}' for a, b, k, s in ww]
extra += ['whale groups (connected through whale-creator / whale-whale links):'] + ['  ' + ', '.join(x[:8] for x in v) for v in comp.values()]
open(f'{OUT}/summary_links.txt', 'a').write('\n'.join(extra) + '\n')
print('\n'.join(extra))
json.dump(dict(ww=ww, comps=list(comp.values())), open(f'{S}/whale_groups.json', 'w'))
