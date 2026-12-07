"""seed.py [--out FILE] [--dry]: build / refresh the trusted-whale history (whale_events.jsonl) for aiden-live-whale.
Sources, deduped on (mint, user, ets), sorted by ets:
  1 the backtest's whale rows (research/whaleexit/trusted.py inputs): scratch/whalec2/rp_P2_final/2026-*.jsonl +
    scratch/whaleexit/rp/2026-12-07.jsonl (history from 29 Nov 22h)
  2 a fresh whale-replay (target-whalek, K=1) over the frames from 1 h before source 1's newest whale to the newest relay
    hour (incl. the hour being written) -> scratch/whalek/seed_replay/<UTC stamp>.jsonl
  3 the events already in FILE (if any)
FILE defaults to /root/aiden-bot/data-live-whale/whale_events.jsonl; written to FILE.tmp then renamed (mode 644). Refuses
while any process holds FILE open (a running new-binary bot appends to it: stop it first or the rename loses its appends).
Rerunnable: run it right before the deploy's restart (the old binary never writes FILE). Prints counts only.
run: /root/skadoosh-pump/.venv/bin/python research/live/whalek/seed.py"""
import sys, os, json, glob, time, subprocess, datetime as dt
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else '/root/aiden-bot/data-live-whale/whale_events.jsonl'
BIN = '/root/aiden-bot/target-whalek/release/aiden-live'
FR = '/root/pump-feed/data/frames'
SC = '/root/.hermes/cache/scratch'
SRC = sorted(glob.glob(f'{SC}/whalec2/rp_P2_final/2026-*.jsonl')) + [f'{SC}/whaleexit/rp/2026-12-07.jsonl']


def holders(path):
    rp = os.path.realpath(path); out = []
    for fd in glob.glob('/proc/[0-9]*/fd/*'):
        try:
            if os.readlink(fd) == rp: out.append(fd.split('/')[2])
        except OSError:
            pass
    return sorted(set(out))


if os.path.exists(OUT) and holders(OUT):
    sys.exit(f'refused: {OUT} is open by pid(s) {holders(OUT)} (a running bot appends to it); stop it first')
W = {}


def add(d, src):
    k = (d['mint'], d['user'], int(d['ets']))
    if k not in W:
        W[k] = {'ets': int(d['ets']), 'mint': d['mint'], 'user': d['user'], 'sol': d.get('sol', 0)}
        n[src] += 1


n = {'backtest': 0, 'replay': 0, 'file': 0}
for f in SRC:
    for l in open(f):
        if '"whale"' in l:
            d = json.loads(l)
            if d.get('type') == 'whale': add(d, 'backtest')
base_newest = max(w['ets'] for w in W.values())
# 2: replay from 1 h before the backtest's newest whale to the newest relay hour
start = (base_newest // 3600 - 1) * 3600
files = []
for h in range(start, int(time.time()) // 3600 * 3600 + 3600, 3600):
    t = dt.datetime.fromtimestamp(h, dt.timezone.utc)
    p = f'{FR}/{t:%Y-%m-%d}/relay-{t:%H}.ndjson.gz'
    if os.path.exists(p): files.append(p)
os.makedirs(f'{SC}/whalek/seed_replay', exist_ok=True)
rp = f'{SC}/whalek/seed_replay/{time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())}.jsonl'
t = time.time()
cmd = ['systemd-run', '--scope', '--quiet', '-p', 'CPUQuota=200%', '-p', 'MemoryMax=4G', 'nice', '-n', '19', BIN, 'whale-replay', '--out', rp] + files
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode != 0:
    sys.exit(f'whale-replay failed ({r.returncode}): {r.stderr[-800:]}')
for l in open(rp):
    if '"whale"' in l:
        d = json.loads(l)
        if d.get('type') == 'whale': add(d, 'replay')
if os.path.exists(OUT):
    for l in open(OUT):
        try:
            d = json.loads(l); add(d, 'file')
        except (ValueError, KeyError):
            pass
rows = sorted(W.values(), key=lambda w: (w['ets'], w['mint'], w['user']))
newest = rows[-1]['ets']
print(f'replay {files[0].split("frames/")[1]} .. {files[-1].split("frames/")[1]} ({len(files)} files, {time.time()-t:.0f} s) -> {rp}')
print(f'events: {len(rows)} (new from backtest {n["backtest"]}, replay {n["replay"]}, existing file {n["file"]}); '
      f'{len({w["user"] for w in rows})} whale wallets; oldest {dt.datetime.fromtimestamp(rows[0]["ets"], dt.timezone.utc):%m-%d %H:%M} '
      f'newest {dt.datetime.fromtimestamp(newest, dt.timezone.utc):%m-%d %H:%M} UTC ({(time.time()-newest)/60:.0f} min ago)')
if '--dry' in sys.argv:
    print('--dry: not written'); sys.exit(0)
tmp = OUT + '.tmp'
with open(tmp, 'w') as fo:
    for w in rows: fo.write(json.dumps(w, separators=(',', ':')) + '\n')
os.chmod(tmp, 0o644)
os.replace(tmp, OUT)
print(f'written {OUT}')
