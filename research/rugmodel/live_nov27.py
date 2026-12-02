"""COPY of nov27.py for the live check: all of 27 Nov so far (relay-00..02), outputs in scratch/rugmodel_live.
27 Nov 00:00-~00:45 UTC rows (no launch table yet) for the NIGGY episode check.
Sources (read-only): paper bot data/decisions.jsonl (every launch: mint, ts, slot, fp's 81 inputs), data/outcomes.jsonl
(same engine outcome as the launch table), relay 2026-11-27 relay-00 CreateEvents (name, symbol, creator),
live data-live/decisions.jsonl (F1 score, cut, 16 fast inputs of the live picks) and data-live/trades.jsonl (real results).
Writes scratch/rugmodel/nov27_launches.parquet, nov27_picks.parquet, nov27_live_trades.parquet.
"""
import json, os, re, gzip, zlib, base64, struct, unicodedata, glob
import numpy as np, pandas as pd
S = '/root/.hermes/cache/scratch/rugmodel_live'
T27 = 1795737600
FP = json.load(open('/root/aiden-bot/models/meta.json'))['models']['fp']['features']
FAST = [f'{k}_{c}' for k in ('nm', 'sy') for c in ('n10', 'n30', 'n60', 'rug10', 'rug30', 'rug60', 'rugsh60', 'since_rug')]

def tail_rows(f, nbytes):
    fh = open(f, 'rb'); fh.seek(max(0, os.path.getsize(f) - nbytes)); fh.readline()
    for l in fh:
        try: yield json.loads(l)
        except Exception: pass

D = [r for r in tail_rows('/root/aiden-bot/data/decisions.jsonl', 40_000_000) if r['ts'] >= T27 - 1800]
D = pd.DataFrame([dict(mint=r['mint'], ts=r['ts'], slot=r['slot'], **r['f']) for r in D]).drop_duplicates('mint')
O = pd.DataFrame([r for r in tail_rows('/root/aiden-bot/data/outcomes.jsonl', 8_000_000) if r['ts'] >= T27 - 1800]).drop_duplicates('mint', keep='last')
print('paper decisions', len(D), 'outcomes', len(O), 'decision ts', D.ts.min(), D.ts.max())

# CreateEvents
ALPH = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58(b):
    n = int.from_bytes(b, 'big'); o = ''
    while n: n, r = divmod(n, 58); o = ALPH[r] + o
    return '1' * (len(b) - len(b.lstrip(b'\0'))) + o
pfx = base64.b64encode(bytes([27, 114, 169, 77, 222, 235, 99, 118]) + b'\0')[:8]
RE = re.compile(rb'Program data: (' + re.escape(pfx) + rb'[A-Za-z0-9+/=]+)')
rows = []
for f in ['/root/pump-feed/data/frames/2026-11-26/relay-23.ndjson.gz', '/root/pump-feed/data/frames/2026-11-27/relay-00.ndjson.gz', '/root/pump-feed/data/frames/2026-11-27/relay-01.ndjson.gz', '/root/pump-feed/data/frames/2026-11-27/relay-02.ndjson.gz']:
    try:
        with gzip.open(f, 'rb') as fh:
            for line in fh:
                if b'logsNotification' not in line[:2000]: continue
                for p in RE.findall(line):
                    d = base64.b64decode(p + b'=' * (-len(p) % 4)); o = 8; s = []
                    try:
                        for _ in range(3):
                            k = struct.unpack_from('<I', d, o)[0]; s.append(d[o + 4:o + 4 + k].decode('utf-8', 'replace')); o += 4 + k
                        mint = b58(d[o:o + 32]); user = b58(d[o + 64:o + 96]); creator = b58(d[o + 96:o + 128])
                    except Exception: continue
                    rows.append((mint, s[0], s[1], user, creator))
    except (EOFError, zlib.error, OSError) as e:
        print('read stop', f, repr(e)[:80])
CE = pd.DataFrame(rows, columns=['mint', 'name', 'symbol', 'user', 'ev_creator']).drop_duplicates('mint')
# which field is the launch table's `creator`? check on 26 Nov 23h
L26 = pd.read_parquet('/root/aiden-bot/pipeline/launches/2026-11-26.parquet', columns=['mint', 'name', 'creator'])
m = CE.merge(L26, on='mint')
print('26 Nov 23h check: n', len(m), 'name equal', (m.name_x == m.name_y).mean(), 'creator==ev_creator', (m.creator == m.ev_creator).mean(),
      'creator==user', (m.creator == m.user).mean())
CE['creator'] = CE.ev_creator if (m.creator == m.ev_creator).mean() >= (m.creator == m.user).mean() else CE.user
X = D[D.ts >= T27].merge(CE[['mint', 'name', 'symbol', 'creator']], on='mint', how='left').merge(
    O[['mint', 'ret', 'why', 'secs', 'gap']], on='mint', how='left')
X['day'] = '2026-11-27'
print('27 Nov launches', len(X), 'with name', X.name.notna().mean(), 'with outcome', X.ret.notna().mean(), 'max ts', X.ts.max())
X.to_parquet(f'{S}/nov27_launches.parquet')
# live picks
LD = [json.loads(l) for l in open('/root/aiden-bot/data-live/decisions.jsonl')]
LD = [r for r in LD if r['t0'] >= T27 and r.get('model') == 'f1' and r.get('score') is not None]
PK = pd.DataFrame([dict(mint=r['mint'], s=r['score'], cut=r['cut_q98'], action=r['action'], want=r['want'],
                        **dict(zip(FAST, [np.nan if v is None else v for v in r['f1_fast']]))) for r in LD]).drop_duplicates('mint')
print('live F1 decisions 27 Nov', len(PK), PK.action.value_counts().to_dict())
PK.to_parquet(f'{S}/nov27_picks.parquet')
TR = {}
for l in open('/root/aiden-bot/data-live/trades.jsonl'):
    r = json.loads(l); TR[r['id']] = r
TR = pd.DataFrame([dict(mint=r['mint'], name=r.get('name'), opened=r.get('opened_at'), state=r.get('state'), size=(r.get('fill') or {}).get('cost_sol'),
                        net=r.get('chain_net_sol', r.get('net_sol')), ret=r.get('ret'), reason=(r.get('sale') or {}).get('reason'), score=r.get('score'),
                        cutoff=r.get('cutoff'), dry=r.get('dry'))
                   for r in TR.values() if (r.get('opened_at') or 0) >= T27 - 86400 * 2])
TR.to_parquet(f'{S}/nov27_live_trades.parquet'); print('live trades 25-27 Nov', len(TR))
