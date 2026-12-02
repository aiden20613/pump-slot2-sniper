"""Latency probe on fresh launches (read-only): tails the current pump-feed relay hour file (flushed every ~2 s), and for
~30 new SOL creates measures, at the age we first see them: metadata JSON fetch, image fetch, Helius getSignaturesForAddress(mint)
and (creator) visibility, getTransaction(create sig), pump.fun API (user profile, created-coins count, trades).
-> scratch/rugstudy/probe.jsonl"""
import gzip, json, time, os, re, sys, base64, struct, datetime, urllib.request, threading, io
sys.path.insert(0, '/root/aiden-bot/research/rugstudy'); import hel
S = '/root/.hermes/cache/scratch/rugstudy'
RE_CE = re.compile(rb'Program data: (G3KpTd7r[A-Za-z0-9+/=]+)')
ALPH = b'123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
def b58enc(b):
    n = int.from_bytes(b, 'big'); out = bytearray()
    while n: n, r = divmod(n, 58); out.append(ALPH[r])
    pad = len(b) - len(b.lstrip(b'\0')); return (ALPH[0:1] * pad + bytes(reversed(out))).decode()
def rstr(d, o):
    n = struct.unpack_from('<I', d, o)[0]; return d[o + 4:o + 4 + n].decode('utf-8', 'replace'), o + 4 + n
def http(u, mx=300000):
    t = time.time()
    try:
        r = urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'Mozilla/5.0'}), timeout=5); b = r.read(mx)
        return r.status, round((time.time() - t) * 1000), b
    except urllib.error.HTTPError as e: return e.code, round((time.time() - t) * 1000), b''
    except Exception as e: return type(e).__name__, round((time.time() - t) * 1000), b''
IPFS = re.compile(r'/ipfs/([A-Za-z0-9]{40,70})')
def murl(u):
    m = IPFS.search(u or ''); return 'https://pump.mypinata.cloud/ipfs/' + m.group(1) if m else u
def probe(c):
    now = lambda: round(time.time() - c['recv_us'] / 1e6, 3)
    row = dict(mint=c['mint'], host=(c['uri'].split('/')[2] if c['uri'].startswith('http') else None), age_seen=now())
    a0 = now(); st, ms, b = http(murl(c['uri'])); row['meta'] = dict(age=a0, st=st, ms=ms)
    try:
        js = json.loads(b); img = js.get('image'); row['meta']['socials'] = [k for k in ('twitter', 'telegram', 'website') if js.get(k)]
        if img: a0 = now(); st, ms, bb = http(murl(img), 3_000_000); row['img'] = dict(age=a0, st=st, ms=ms, n=len(bb))
    except Exception: pass
    t = time.time(); a0 = now(); s = hel.rpc('getSignaturesForAddress', [c['mint'], {'limit': 1000}], cache=False)
    row['sig_mint'] = dict(age=a0, ms=round((time.time() - t) * 1000), n=len(s) if s else 0, has_create=bool(s) and any(x['signature'] == c['sig'] for x in s))
    t = time.time(); a0 = now(); s = hel.rpc('getSignaturesForAddress', [c['creator'], {'limit': 100}], cache=False)
    row['sig_creator'] = dict(age=a0, ms=round((time.time() - t) * 1000), n=len(s) if s else 0, has_create=bool(s) and any(x['signature'] == c['sig'] for x in s))
    t = time.time(); a0 = now(); tx = hel.rpc('getTransaction', [c['sig'], {'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 1, 'commitment': 'confirmed'}], cache=False)
    row['gtx'] = dict(age=a0, ms=round((time.time() - t) * 1000), ok=tx is not None)
    a0 = now(); st, ms, b = http('https://frontend-api-v3.pump.fun/users/' + c['creator']); row['pf_user'] = dict(age=a0, st=st, ms=ms)
    a0 = now(); st, ms, b = http(f"https://frontend-api-v3.pump.fun/coins-v2/user-created-coins/{c['creator']}?limit=1&offset=0&includeNsfw=true")
    try: cnt = json.loads(b).get('count')
    except Exception: cnt = None
    row['pf_created'] = dict(age=a0, st=st, ms=ms, count=cnt)
    a0 = now(); st, ms, b = http(f"https://frontend-api-v3.pump.fun/trades/solana:5eykt4UsFv8P8NJdTREpY1vzqKqZKvdp/{c['mint']}?limit=50")
    try: nt = len(json.loads(b).get('trades', []))
    except Exception: nt = None
    row['pf_trades'] = dict(age=a0, st=st, ms=ms, n=nt)
    open(f'{S}/probe.jsonl', 'a').write(json.dumps(row) + '\n')
def main(n=30, dur=240):
    d = datetime.datetime.now(datetime.UTC); f = f'/root/pump-feed/data/frames/{d:%Y-%m-%d}/relay-{d:%H}.ndjson.gz'
    seen = set(); got = 0; t_end = time.time() + dur; th = []
    import zlib
    fh = open(f, 'rb'); dec = zlib.decompressobj(16 + zlib.MAX_WBITS); buf = b''
    def feed(raw):
        nonlocal dec
        out = b''
        while raw:
            out += dec.decompress(raw); raw = b''
            if dec.eof:
                raw = dec.unused_data; dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        return out
    buf = feed(fh.read()).split(b'\n')[-1]
    while time.time() < t_end and got < n:
        time.sleep(0.3)
        raw = fh.read()
        if not raw: continue
        data = buf + feed(raw); lines = data.split(b'\n'); buf = lines[-1]; lines = lines[:-1]
        for line in lines[-3000:]:
            if b'G3KpTd7r' not in line or b'"err":null' not in line: continue
            try: j = json.loads(line)
            except Exception: continue
            if time.time() - j['recv_us'] / 1e6 > 4: continue
            for p in RE_CE.findall(line):
                d_ = base64.b64decode(p + b'=' * (-len(p) % 4)); nm, o = rstr(d_, 8); sy, o = rstr(d_, o); uri, o = rstr(d_, o)
                mint = b58enc(d_[o:o + 32]); cr = b58enc(d_[o + 96:o + 128])
                if mint in seen or not mint.endswith('pump'): continue
                seen.add(mint); got += 1
                c = dict(mint=mint, uri=uri, creator=cr, sig=j['signature'], recv_us=j['recv_us'])
                t = threading.Thread(target=probe, args=(c,)); t.start(); th.append(t)
                if got >= n: break
    for t in th: t.join()
if __name__ == '__main__':
    main()
