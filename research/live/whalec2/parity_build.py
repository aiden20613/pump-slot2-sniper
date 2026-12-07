"""parity_build.py OUTDIR REPLAYDIR: link files for the c2 parity (research/walletlink/pit c2 = pit_bt_ext.py selC2).
  P1_bt.bin    pit_bt_ext.py's own inputs: whale known times from ext/launch_pit.parquet, participants table-wide
               (creator + slot 0-1 buyers of every table launch; union_at = edge activation), hubs = none (pit_bt found 0)
  P2_live.bin  the sidecar's live inputs: known whales and participants point in time from the bot's own whale-replay
               (REPLAYDIR/*.jsonl, ingested exactly as tools/whale_links.py run does; union_at = max(activation, first
               time the wallet was a participant / known whale))
  P3_lag.bin   P2 + the sidecar's fetch delays: a new whale's history usable 120 s after it is known, later txs only at
               the next 30-min refresh (approximation: refresh grid from the known time)
Histories: scratch/walletlink/pit/hist_pit.sqlite (the backtest's cache, every whale), imported with the sidecar's code.
run: skadoosh python parity_build.py /root/.hermes/cache/scratch/whalec2/lf /root/.hermes/cache/scratch/whalec2/rp0"""
import sys, os, glob, json, time, math
import pandas as pd
os.environ['WL_NO_RPC'] = '1'
sys.path.insert(0, '/root/aiden-bot/tools')
import whale_links as WL

OUT, RP = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
S = '/root/.hermes/cache/scratch/walletlink/pit'
HIST = f'{S}/hist_pit.sqlite'
T = pd.read_parquet(f'{S}/ext/launch_pit.parquet')
S0 = pd.read_parquet(f'{S}/ext/s0.parquet'); S0 = S0[S0.isb == 1]
known_bt = T[T.whale].groupby('w_user').w_ets.min().to_dict()
parts_bt = set(S0.user) | set(T.creator)
AT = int(T.ts.max()) + 3600

# one state db with every cached history (edges are per whale; build() keeps only known whales)
st = f'{OUT}/state.sqlite'
for f in glob.glob(st + '*'): os.remove(f)
WL.WL_DIR = OUT
t = time.time(); WL.seed_hist([HIST]); print(f'histories imported in {time.time()-t:.0f}s')
c = WL.db(st)
print('P1', WL.build(c, f'{OUT}/P1_bt.bin', AT, known_override=known_bt, parts_override=parts_bt, hub=set()))
# P2: the replay's participants + whales (all days, in file order; first time wins)
for f in sorted(glob.glob(f'{RP}/*.jsonl')):
    p, w, nw = WL.ingest_rows(c, (json.loads(l) for l in open(f)))
    print(os.path.basename(f), 'participants', p, 'whale launches', w, 'new whales', len(nw))
known_lv = dict(c.execute('select user, known from whale where known < ?', (WL.NEVER,)))
print('known whales: backtest', len(known_bt), 'replay', len(known_lv), 'both', len(set(known_bt) & set(known_lv)),
      'same known time', sum(known_bt[w] == known_lv.get(w) for w in known_bt))
print('P2', WL.build(c, f'{OUT}/P2_live.bin', AT, hub=set()))
def lag(w, o, bt, k):
    a = max(bt, k + 120)
    if bt <= k + 120: return a
    return k + 60 + math.ceil((bt - k) / 1800) * 1800
print('P3', WL.build(c, f'{OUT}/P3_lag.bin', AT, hub=set(), edge_at=lag))
