"""Off-chain metadata for every window launch (sample coins first, then the rest) + image bytes hash/dHash for sample coins.
Polite: <= 4.5 HTTP requests/s overall, 5 s timeouts, no images kept. Resumable -> scratch/rugstudy/meta.jsonl
NOTE: fetched ~1 day after launch: dead links now may have been alive at launch (hindsight), see report."""
import json, os, re, time, hashlib, threading, io, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, numpy as np
from PIL import Image
S = '/root/.hermes/cache/scratch/rugstudy'; OUT = f'{S}/meta.jsonl'
C = pd.read_parquet(f'{S}/coins.parquet', columns=['mint', 'uri', 'ts'])
SM = set(pd.read_parquet(f'{S}/sample.parquet', columns=['mint']).mint)
C['ins'] = C.mint.isin(SM)
C = C.sort_values(['ins', 'ts'], ascending=[False, True])
done = set()
if os.path.exists(OUT):
    for l in open(OUT): done.add(json.loads(l)['mint'])
LK = threading.Lock(); RL = threading.Lock(); LAST = [0.0]
GAP = 1 / 4.5
def tick():
    with RL:
        w = LAST[0] + GAP - time.time()
        if w > 0: time.sleep(w)
        LAST[0] = time.time()
IPFS = re.compile(r'/ipfs/([A-Za-z0-9]{40,70})')
def urls(u):
    if not isinstance(u, str) or not u.startswith('http'): return []
    m = IPFS.search(u)
    if m: return ['https://pump.mypinata.cloud/ipfs/' + m.group(1), 'https://ipfs.filebase.io/ipfs/' + m.group(1)] + ([u] if 'ipfs.io' not in u else [])
    return [u]
def get(u, mx):
    tick(); t = time.time()
    req = urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=5) as r:
        b = r.read(mx); return b, time.time() - t, r.headers.get('Content-Type')
def dhash(b):
    im = Image.open(io.BytesIO(b)); im.draft('L', (64, 64)); im = im.convert('L').resize((9, 8), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16); d = (a[:, 1:] > a[:, :-1]).flatten()
    return int(''.join('1' if x else '0' for x in d), 2), im.size
KEEP = ('name', 'symbol', 'description', 'image', 'twitter', 'telegram', 'website', 'createdOn', 'showName')
def one(r):
    row = dict(mint=r.mint, uri=r.uri)
    js = None
    for u in urls(r.uri):
        try:
            b, dt, ct = get(u, 300000); js = json.loads(b); row['meta_ms'] = round(dt * 1000); row['meta_via'] = u.split('/')[2]; break
        except Exception as e:
            row['meta_err'] = type(e).__name__ + ':' + str(e)[:60]
    if isinstance(js, dict):
        row.pop('meta_err', None)
        row['keys'] = sorted(js.keys())[:30]
        for k in KEEP:
            v = js.get(k)
            if isinstance(v, (str, int, float, bool)): row[k] = str(v)[:300]
        if r.ins and isinstance(js.get('image'), str):
            for u in urls(js['image']):
                try:
                    b, dt, ct = get(u, 3_000_000)
                    row['img_sha'] = hashlib.sha256(b).hexdigest()[:24]; row['img_bytes'] = len(b); row['img_ms'] = round(dt * 1000); row['img_ct'] = ct
                    try: h, _ = dhash(b); row['img_dhash'] = h
                    except Exception as e: row['img_dhash_err'] = type(e).__name__
                    break
                except Exception as e:
                    row['img_err'] = type(e).__name__ + ':' + str(e)[:60]
    with LK: open(OUT, 'a').write(json.dumps(row) + '\n')
    return r.mint
if __name__ == '__main__':
    todo = [r for r in C.itertuples() if r.mint not in done]
    print('todo', len(todo), flush=True); t = time.time()
    with ThreadPoolExecutor(6) as ex:
        for i, m in enumerate(ex.map(one, todo)):
            if i % 500 == 0: print(i, round(time.time() - t), 's', flush=True)
    print('done', flush=True)
